//! What the parse pool hands the writer: a batch of one input's bytes and
//! parsed rows, and how blocks and events are packed for storage.

use super::*;
use crate::blobs::FileFacts;

/// The input a batch belongs to, as `inputs.db` names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputKey {
    /// `inputs.db` input id: a location's stable id, or the BLAKE3 of an
    /// imported file's bytes.
    pub id: String,
    /// The origin that parses it (`claude-code`).
    pub format: String,
    /// Which route its parses are: the route precedence composes a
    /// message seen through several routes from them.
    pub route: polylogue_model::Route,
}

/// One look at a file that found something.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Observation {
    pub machine: String,
    pub host: String,
    pub path: String,
    /// The location's bytes as read; `path` is only its display label.
    pub path_bytes: Vec<u8>,
    pub facts: Option<FileFacts>,
    pub seen_at_ms: i64,
    /// Membership established by this explicit import, independent of byte deduplication.
    pub import: Option<ImportMember>,
    /// The container the member was read from, independent of imports.
    pub container: Option<InContainer>,
    /// A tool database's write-ahead log as the read that made this
    /// observation found it; `facts` are the database file's.
    pub database: Option<DatabaseLog>,
}

/// A tool database's write-ahead log beside its file: its facts, or `None`
/// when there was no log file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatabaseLog {
    pub wal: Option<FileFacts>,
}

/// Engine-authored membership of one import. It does not assert that
/// every expected export member was present or stored.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportMember {
    pub version: u8,
    pub import_id: String,
    pub member: String,
    /// Receiver-computed import context, independent of claims in the bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorship: Option<polylogue_model::authorship::Authorship>,
    /// This occurrence was preserved intact after its container reader
    /// refused expansion. This says nothing about another reading of the bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_expanded: Option<String>,
    /// The format chosen for this import, separate from the input's own metadata.
    #[serde(skip)]
    pub format: Option<String>,
}

impl ImportMember {
    /// The one current membership format, naming an import and a member.
    pub(crate) fn is_valid(&self) -> bool {
        self.version == 1 && !self.import_id.is_empty() && !self.member.is_empty()
    }
}

/// The container an imported member was read from. The container's bytes
/// are not stored: this records it (`inputs.container`) and the member's
/// place in it (`inputs.container_member`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InContainer {
    /// BLAKE3 of the container file's bytes.
    pub container: polylogue_model::BlobHash,
    /// zip | tar | tgz | tar.zst | zstd
    pub format: String,
    pub container_length: u64,
    pub member_count: u64,
    /// The member's place in the container's own order.
    pub position: u64,
    /// file | container
    pub kind: String,
    pub path_bytes: Vec<u8>,
    /// The member's length as packed in the container.
    pub stored_length: Option<u64>,
    /// The container's own checksum for the member, as `crc32:<hex>`.
    pub checksum: Option<String>,
    /// The member's time as the container states it, Unix ms.
    pub modified_at: Option<i64>,
    /// Where the container itself sits when it is a member of another.
    pub within: Option<Box<InContainer>>,
    /// The container's directory entries, carried by one of its members.
    pub directories: Vec<ContainerDirectory>,
}

/// A directory entry of a container: recorded in `inputs.container_member`
/// with no input, so the container's listing is whole.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContainerDirectory {
    pub position: u64,
    pub path_bytes: Vec<u8>,
    /// Unix ms, as the container states it.
    pub modified_at: Option<i64>,
}

/// One parse step's rows and where they sit in the input's chain.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsePart {
    control: PartControl,
    pub(crate) output: Output,
}

impl std::ops::Deref for ParsePart {
    type Target = PartControl;
    fn deref(&self) -> &PartControl {
        &self.control
    }
}

impl std::ops::DerefMut for ParsePart {
    fn deref_mut(&mut self) -> &mut PartControl {
        &mut self.control
    }
}

/// Parser controls are editable until the intact callback is consumed.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PartControl {
    /// Which of an export's deliveries this is, counted from 0. An export's
    /// items are not in byte order, so its parse goes on by this number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delivery: Option<u64>,
    /// For an export's delivery, the newest activity time its whole scan
    /// found: the same on every delivery, so the export's place and its
    /// rank between exports are settled before its first conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_newest_at: Option<i64>,
    /// Message positions in reading order for array records, apart from byte ranges.
    pub order_from: Option<u64>,
    pub parse_version: String,
    /// The parser's carried state after the step's last complete record,
    /// for a chain that can go on from there.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present_checkpoint"
    )]
    pub resume: Option<polylogue_model::chain::ParserState>,
    /// Replaces accounting from an earlier parse of this chain.
    pub reset: bool,
    /// Each record restates whole conversations: a later record's version
    /// of a message replaces an earlier one in the same chain.
    pub repeats_whole_conversations: bool,
    pub counts: RecordCounts,
    /// Where the step's bytes start in the chain. 0 means the chain was
    /// parsed from the start, so the step's counts replace earlier ones.
    pub start: u64,
    /// Offset after the last complete record parsed.
    pub parsed_upto: u64,
    /// The step read through the end of the stored bytes: a suffix past
    /// `parsed_upto` is a record still being written.
    pub at_end: bool,
    /// The parser could not go on at `parsed_upto`: these bytes under this
    /// parser version fail the chain. The step carries no rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<polylogue_model::ChainFailure>,
}

mod prepared;
pub(crate) use prepared::{EventFacts, InputEvents, MessageFacts, PreparedPart};

// The replacement spool omits a missing checkpoint. A present null means
// the parser can resume at the byte offset without carrying any data.
fn present_checkpoint<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<polylogue_model::chain::ParserState>, D::Error> {
    serde::Deserialize::deserialize(deserializer).map(Some)
}

impl ParsePart {
    /// An unprepared parse over this byte range. A range beginning at zero
    /// replaces the record counts; row dumps may set `reset` independently.
    pub fn new(
        output: Output,
        counts: RecordCounts,
        range: std::ops::Range<u64>,
        at_end: bool,
    ) -> Self {
        Self {
            output,
            control: PartControl {
                delivery: None,
                export_newest_at: None,
                order_from: None,
                parse_version: String::new(),
                resume: None,
                reset: range.start == 0,
                repeats_whole_conversations: false,
                counts,
                start: range.start,
                parsed_upto: range.end,
                at_end,
                failure: None,
            },
        }
    }

    /// The original callback, before the writer takes ownership.
    pub fn output(&self) -> &Output {
        &self.output
    }

    /// The parser's failure at the start of `range`: no rows, and the chain
    /// fails at `range.start` until its bytes or its parser version change.
    pub fn failed(range: std::ops::Range<u64>, failure: polylogue_model::ChainFailure) -> Self {
        let mut step = Self::new(
            Output::default(),
            RecordCounts::default(),
            range.start..range.start,
            false,
        );
        step.reset = range.start == 0;
        step.failure = Some(failure);
        step
    }
}

/// The chain a parse read, through the stored length the parse was given.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedChain {
    pub input: InputKey,
    pub chain: i64,
    pub length: u64,
}

/// Rows parsed from stored bytes, for the index writer. The checkpoint
/// names the input, the chain and the stored length they were read from,
/// and the state they go on from.
#[derive(Debug)]
pub struct Parsed {
    pub parts: Vec<ParsePart>,
    pub checkpoint: ParseCheckpoint,
    /// Releases the parts' memory after commit or refusal, or when dropped.
    pub release: InFlight,
}

/// A callback that runs once, when the value holding it is dropped. The
/// parse pool puts one in each batch so a job's bytes stay counted in its
/// bytes-in-flight limit until the writer has taken the batch. Parsed
/// rows waiting for the writer are memory too. A clone holds nothing.
#[derive(Default)]
pub struct InFlight(Option<Box<dyn FnOnce() + Send>>);

impl InFlight {
    pub fn new(f: impl FnOnce() + Send + 'static) -> Self {
        Self(Some(Box::new(f)))
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

impl Clone for InFlight {
    fn clone(&self) -> Self {
        Self(None)
    }
}

impl PartialEq for InFlight {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for InFlight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() {
            "InFlight"
        } else {
            "InFlight(none)"
        })
    }
}

/// Archive write work completed since the last writer flush.
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
pub struct ArchiveWriteWork {
    /// Encodings delivered to the byte writer, once per preparation.
    pub blobs_prepared: u64,
    pub decoded_bytes_prepared: u64,
    pub blob_preparation_seconds: f64,
    pub longest_blob_preparation_seconds: f64,
    /// Pre-append catalog lookups, one per distinct hash in a put group.
    pub blob_catalog_lookups: u64,
    pub blob_dedup_seconds: f64,
    pub blob_append_seconds: f64,
    /// Elapsed time waiting for the appended bytes to be synced.
    pub blob_sync_wait_seconds: f64,
    pub blob_catalog_commits: u64,
    /// Blob catalog transaction, including the archive WAL sync.
    pub blob_catalog_commit_seconds: f64,
    pub capture_commits: u64,
    /// Input catalog transaction, including the archive WAL sync.
    pub capture_commit_seconds: f64,
}

impl ArchiveWriteWork {
    pub fn add(&mut self, other: Self) {
        self.blobs_prepared += other.blobs_prepared;
        self.decoded_bytes_prepared += other.decoded_bytes_prepared;
        self.blob_preparation_seconds += other.blob_preparation_seconds;
        self.longest_blob_preparation_seconds = self
            .longest_blob_preparation_seconds
            .max(other.longest_blob_preparation_seconds);
        self.blob_catalog_lookups += other.blob_catalog_lookups;
        self.blob_dedup_seconds += other.blob_dedup_seconds;
        self.blob_append_seconds += other.blob_append_seconds;
        self.blob_sync_wait_seconds += other.blob_sync_wait_seconds;
        self.blob_catalog_commits += other.blob_catalog_commits;
        self.blob_catalog_commit_seconds += other.blob_catalog_commit_seconds;
        self.capture_commits += other.capture_commits;
        self.capture_commit_seconds += other.capture_commit_seconds;
    }

    pub fn is_empty(&self) -> bool {
        self.blobs_prepared == 0 && self.blob_catalog_lookups == 0 && self.capture_commits == 0
    }
}

/// What the writer did since the last flush.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WriteReport {
    pub batches: u64,
    pub messages: u64,
    pub transactions: u64,
    pub segment_syncs: u64,
    pub segment_bytes_written: u64,
    pub blobs_appended: u64,
    pub blobs_deduplicated: u64,
    pub archive_write: ArchiveWriteWork,
    /// Failed writes and publications, with their causes.
    pub errors: Vec<polylogue_model::Failure>,
}

impl WriteReport {
    /// The report's failures as one error, or `None` when every write
    /// committed: the first failure's cause and code, every sentence.
    pub fn failed(&self) -> Option<crate::StoreError> {
        polylogue_model::Failure::joined(&self.errors).map(crate::StoreError::Failed)
    }
}

/// Outcome of the outer transaction shared by all its accepted parse units.
#[derive(Debug)]
pub enum PublicationOutcome {
    Visible,
    RolledBack(polylogue_model::Failure),
    /// The owner disappeared or could not establish the outcome of COMMIT.
    Unknown,
}

#[derive(Clone, Debug, Default)]
pub struct CommitResult(Arc<std::sync::OnceLock<PublicationOutcome>>);

impl CommitResult {
    /// None while the writer still owns the open transaction.
    pub fn outcome(&self) -> Option<&PublicationOutcome> {
        self.0.get()
    }

    fn allows(&self, open: Option<&Self>) -> bool {
        match self.outcome() {
            Some(PublicationOutcome::Visible) => true,
            None => open.is_some_and(|other| Arc::ptr_eq(&other.0, &self.0)),
            Some(_) => false,
        }
    }
}

/// The unique resolving end. Unwinding cannot leave an input busy forever.
pub(super) struct Publisher {
    pub receipt: CommitResult,
    pub progress: Arc<WriterPublication>,
}

impl Publisher {
    pub fn resolve(&self, outcome: PublicationOutcome) {
        if self.receipt.0.set(outcome).is_ok() {
            self.progress.wake();
        }
    }
}

impl Drop for Publisher {
    fn drop(&mut self) {
        self.resolve(PublicationOutcome::Unknown);
    }
}

/// Authority for one parser continuation. An index counter identifies
/// a *published* state only within its generation. Before publication
/// even the same counter and offset can belong to a different transaction.
#[derive(Debug, Clone)]
pub struct ParseCheckpoint {
    files: Weak<IndexFiles>,
    input: InputKey,
    chain: i64,
    length: u64,
    version: String,
    through: u64,
    pub(super) state: Option<CheckpointState>,
    receipt: Option<CommitResult>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CheckpointState {
    stamp: (i64, bool),
    parsed_to: u64,
}

impl ParseCheckpoint {
    pub(super) fn read_from(&self) -> ParsedChain {
        ParsedChain {
            input: self.input.clone(),
            chain: self.chain,
            length: self.length,
        }
    }

    pub fn receipt(&self) -> Option<&CommitResult> {
        self.receipt.as_ref()
    }

    /// End of the accepted prefix. Until publication this cursor is valid
    /// only for a continuation carrying this checkpoint's result.
    pub fn parsed_to(&self) -> u64 {
        self.state.map_or(0, |state| state.parsed_to)
    }

    fn state(conn: &Connection, input: &str, chain: i64) -> Result<Option<CheckpointState>> {
        let mut statement = conn.prepare_cached(
            "SELECT p.commit_number, p.force_reparse, p.parsed_length FROM input_key k
             JOIN parse_state p ON p.input_pk=k.pk WHERE k.id=?1 AND p.chain=?2",
        )?;
        Ok(statement
            .query_row(params![input, chain], |row| {
                Ok(CheckpointState {
                    stamp: (row.get(0)?, row.get(1)?),
                    parsed_to: row.get(2)?,
                })
            })
            .optional()?)
    }

    pub(super) fn accepted(mut self, parse: ParseCommitted, receipt: Option<CommitResult>) -> Self {
        if self.state.map(|state| state.stamp) != parse.stamp {
            self.state = parse.stamp.map(|stamp| CheckpointState {
                stamp,
                parsed_to: parse.parsed_length,
            });
            self.receipt = receipt;
        }
        self
    }

    pub fn current(&self, reader: &crate::Reader<'_>) -> Result<bool> {
        if self
            .receipt
            .as_ref()
            .is_some_and(|receipt| !receipt.allows(None))
            || !self.matches(reader.index_files()?, reader.conn()?)?
        {
            return Ok(false);
        }
        // A queued task can still take the newest end before decoding.
        match self.validate_source(reader.conn()?, false) {
            Ok(()) => Ok(true),
            Err(StoreError::SourceChanged(_)) => Ok(false),
            Err(error) => Err(error),
        }
    }

    pub(super) fn stamp(&self, conn: &Connection) -> Result<Option<(i64, bool)>> {
        Ok(Self::state(conn, &self.input.id, self.chain)?.map(|state| state.stamp))
    }

    /// Whether `conn` sees the chain's parse as this checkpoint has it.
    pub(super) fn names_parse_in(&self, conn: &Connection) -> Result<bool> {
        Ok(Self::state(conn, &self.input.id, self.chain)? == self.state)
    }

    pub(super) fn check_state(&self, conn: &Connection) -> Result<()> {
        if !self.names_parse_in(conn)? {
            return Err(StoreError::SourceChanged("the chain was parsed again"));
        }
        Ok(())
    }

    fn matches(&self, files: &Arc<IndexFiles>, conn: &Connection) -> Result<bool> {
        Ok(self.files.ptr_eq(&Arc::downgrade(files)) && self.names_parse_in(conn)?)
    }

    pub(super) fn check(
        &self,
        writer: &IndexWriterThread,
        input: &InputKey,
        chain: i64,
        length: u64,
        version: &str,
    ) -> Result<()> {
        let open = writer.batch.as_ref().map(|batch| &batch.publisher.receipt);
        if &self.input != input
            || self.chain != chain
            || self.length != length
            || self.version != version
            || self
                .receipt
                .as_ref()
                .is_some_and(|receipt| !receipt.allows(open))
            || !self.files.ptr_eq(&Arc::downgrade(&writer.files))
        {
            return Err(StoreError::SourceChanged(
                "the parse no longer continues this checkpoint",
            ));
        }
        Ok(())
    }

    /// Check the exact supplying input inside the unit's archive read.
    /// Other inputs advancing cannot invalidate a parser's work.
    pub(super) fn check_source(&self, archive: &Connection) -> Result<()> {
        // An append at the same location only extends an immutable chain.
        // Publish work already decoded at that cut. The later commit still
        // makes the suffix pending. A new observation can change how the
        // input is read, even when its bytes are unchanged.
        self.validate_source(archive, true)
    }

    fn validate_source(&self, archive: &Connection, allow_growth: bool) -> Result<()> {
        let through = crate::source::commit_number(archive, ArchiveSchema::Inputs)?;
        if through < self.through {
            return Err(StoreError::SourceChanged(
                "the supplying archive position is unavailable",
            ));
        }
        if through == self.through {
            return Ok(());
        }
        // A parser may have fallen behind by one append to an unrelated
        // file, or by an entire import. First bound the number of intervening
        // rows using only the commit indexes. For a small delta, seek those
        // rows directly instead of scanning the input's complete history.
        // On a larger delta let SQLite seek the input as before.
        let many: bool = archive.scalar(
            "SELECT EXISTS(
                 SELECT 1 FROM inputs.observation WHERE commit_number>?1
                 UNION ALL SELECT 1 FROM inputs.revision WHERE commit_number>?1
                 UNION ALL SELECT 1 FROM inputs.extent WHERE NOT ?2 AND commit_number>?1
                 LIMIT 1 OFFSET 32)",
            params![self.through, allow_growth],
        )?;
        let (observations, revisions, extents) = if many {
            ("", "", "")
        } else {
            (
                "INDEXED BY observation_commit_number",
                "INDEXED BY revision_commit_number",
                "INDEXED BY extent_commit_number",
            )
        };
        let moved: bool = archive.scalar(
            &format!(
                "SELECT EXISTS(SELECT 1 FROM inputs.observation {observations}
                               WHERE input=?1 AND commit_number>?2)
                 OR EXISTS(SELECT 1 FROM inputs.revision {revisions}
                           WHERE input=?1 AND commit_number>?2
                             AND (NOT ?4 OR kind!='appended' OR chain!=?3))
                 OR (NOT ?4 AND EXISTS(SELECT 1 FROM inputs.extent {extents}
                                       WHERE input=?1 AND chain=?3 AND commit_number>?2))"
            ),
            params![self.input.id, self.through, self.chain, allow_growth],
        )?;
        if moved {
            return Err(StoreError::SourceChanged(
                "the input changed after planning its parse",
            ));
        }
        Ok(())
    }
}

impl crate::Reader<'_> {
    /// Take this on the same reader that selected the pending chain.
    pub fn parse_checkpoint(
        &self,
        input: &InputKey,
        chain: i64,
        length: u64,
        version: &str,
    ) -> Result<ParseCheckpoint> {
        Ok(ParseCheckpoint {
            files: Arc::downgrade(self.index_files()?),
            input: input.to_owned(),
            chain,
            length,
            version: version.to_owned(),
            through: crate::source::commit_number(self.conn()?, ArchiveSchema::Inputs)?,
            state: ParseCheckpoint::state(self.conn()?, &input.id, chain)?,
            receipt: None,
        })
    }
}
