//! What the parse pool hands the writer: a batch of one input's bytes and
//! parsed rows, and how blocks and events are packed for storage.

use super::*;

/// The input a batch belongs to, as `archive.db` names it.
#[derive(
    Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct InputKey {
    /// `archive.db` input id: a location's stable id, or the BLAKE3 of an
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
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ParsePart {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delivery: Option<polylogue_model::batch::ExportDelivery>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume: Option<polylogue_model::chain::ParserState>,
    /// Replaces accounting from an earlier parse of this chain.
    pub reset: bool,
    pub(crate) output: Output,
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
    /// Packed message, text and event rows produced together on the parse pool.
    /// Empty until [`Self::prepare`] runs; the writer refuses a step without them.
    #[serde(skip)]
    pub(crate) prepared: PreparedRows,
    pub(crate) comparison: Option<crate::tool_databases::RowComparison>,
    /// The rows its messages have when its statements alone show them
    /// ([`super::message_rows`]), computed where the part was prepared; the
    /// writer computes them for a part that has none.
    #[serde(skip)]
    pub message_rows: Option<std::sync::Arc<super::MessageRows>>,
}

mod export;
mod prepared;
pub(crate) use prepared::{InputEvents, PreparedRows};

impl ParsePart {
    /// The comparison hashes of the row-dump records parsed in this step.
    pub fn compare_records(&mut self, bytes: &[u8]) -> crate::Result<()> {
        let mut update = crate::tool_databases::RowComparison::records(bytes)?;
        update.from = self.start;
        update.length = self.parsed_upto;
        self.comparison = Some(update);
        Ok(())
    }

    /// Whole row-dump parsers commit their comparison with completion.
    pub fn compare_reader(&mut self, reader: impl std::io::BufRead) -> crate::Result<()> {
        let mut update = crate::tool_databases::RowComparison::read(reader)?;
        update.from = self.start;
        update.length = self.parsed_upto;
        self.comparison = Some(update);
        Ok(())
    }

    /// An unprepared parse over this byte range. A range beginning at zero
    /// replaces the record counts; row dumps may set `reset` independently.
    pub fn new(
        output: Output,
        counts: RecordCounts,
        range: std::ops::Range<u64>,
        at_end: bool,
    ) -> Self {
        Self {
            delivery: None,
            export_newest_at: None,
            order_from: None,
            parse_version: String::new(),
            resume: None,
            reset: range.start == 0,
            repeats_whole_conversations: false,
            output,
            counts,
            start: range.start,
            parsed_upto: range.end,
            at_end,
            failure: None,
            prepared: PreparedRows::default(),
            comparison: None,
            message_rows: None,
        }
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

/// What the writer stores for one input in one step. `new blob` holds the new
/// bytes (already saved when they are a file); `parse` holds the rows
/// parsed from them, if the origin is parsed.
#[derive(Debug, Clone, PartialEq)]
pub struct Batch {
    pub input: InputKey,
    pub change: Change,
    /// Present on the first batch of a change; absent on the later chunks
    /// of a large file stored in several batches (`continues`).
    pub observation: Option<Observation>,
    /// This batch extends the revision the previous batch of this input
    /// started, instead of starting a new one.
    pub continues: bool,
    pub new_blob: Option<NewBlob>,
    /// Bytes records carried inline (base64 images), prepared like new blobs;
    /// blocks name them by hash.
    pub blobs: Vec<NewBlob>,
    /// The chain's stored length after this batch.
    pub length: u64,
    pub parse: Vec<ParsePart>,
    /// Runs when the writer is done with the batch: after its transaction
    /// commits (the writer keeps a transaction's batches to retry them one
    /// at a time), or when a batch is dropped unsent.
    pub release: InFlight,
    /// The receiver's record of the capture read that produced the body; not
    /// parsed payload data.
    pub capture_read: Option<crate::source_read::SourceRead>,
}

/// A callback that runs once, when the value holding it is dropped. The
/// parse pool puts one in each batch so a job's bytes stay counted in its
/// bytes-in-flight limit until the writer has committed the batch; parsed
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
    /// Elapsed time waiting for the appended bytes to be durable.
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
    /// Batches the writer could not store, with the reason. The rest of
    /// their transaction was retried one batch at a time.
    pub errors: Vec<polylogue_model::Failure>,
}

impl WriteReport {
    /// The report's failures as one error, or `None` when every write
    /// committed: the first failure's cause and code, every sentence.
    pub fn failed(&self) -> Option<crate::StoreError> {
        polylogue_model::Failure::joined(&self.errors).map(crate::StoreError::Failed)
    }
}
