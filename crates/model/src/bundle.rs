//! Portable readings over the domain records. Provider bytes stay
//! in their archive; imported stated sources never become local byte extents.

use crate::{
    Author, BlobHash, Document, Event, Link, Message, ReadPosition, Reference, Session, Timestamp,
};
use crate::{CopyMode, CopyRun, PrefixSource};
use serde::{Deserialize, Serialize};

pub mod fragments;
pub use fragments::{
    TextFragment, TextFragmentError, TextFragmentRange, TextFragmentRecord, TextFragmentSource,
    TextSourceVersion, TextSpanOrigin,
};

pub const FORMAT: &str = "polylogue-bundle";
pub const VERSION: u32 = 3;

/// How the reader obtained its selected occurrences. Fixed occurrences keep
/// their order and multiplicity, independent of deduplication of source records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SelectionProof {
    Query {
        query: BlobHash,
    },
    Fixed {
        identity: BlobHash,
        references: Vec<Reference>,
    },
    /// A prior query supplied no selected occurrences to this read step.
    Empty {
        query: BlobHash,
    },
}

impl SelectionProof {
    pub fn fixed(references: Vec<Reference>) -> Result<Self, BundleError> {
        let identity = Self::fixed_identity(&references)?;
        Ok(Self::Fixed {
            identity,
            references,
        })
    }

    fn fixed_identity(references: &[Reference]) -> Result<BlobHash, BundleError> {
        if references.is_empty()
            || references
                .iter()
                .any(|reference| matches!(reference, Reference::Query { .. }))
        {
            return Err(BundleError::InvalidFixedSelection);
        }
        crate::query_objects::FixedReadPopulation::identity(references)
            .map(|identity| BlobHash(identity.0))
            .map_err(|e| BundleError::SelectionEncoding(e.to_string()))
    }

    pub fn validate(&self) -> Result<(), BundleError> {
        if let Self::Fixed {
            identity,
            references,
        } = self
            && *identity != Self::fixed_identity(references)?
        {
            return Err(BundleError::SelectionIdentityMismatch);
        }
        Ok(())
    }
}

/// One reader's immutable context. Streaming batches share this snapshot;
/// delivery computes record counts without collecting the complete selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadSnapshot {
    pub selection: SelectionProof,
    /// The original selector, before resolution to an exact source or query.
    pub selector: String,
    /// A recorded read execution, separate from the objects it reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<crate::RunId>,
    pub ran_at: Timestamp,
    pub read_position: ReadPosition,
    /// The work the daemon had not finished when this was written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<crate::missing::Missing>,
    pub enabled_alternates: Vec<String>,
    pub author: Author,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incomplete: Vec<String>,
}

/// The primary manifest stays small. A directory package names a streamed
/// inventory, rather than collecting all members in the manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub format: String,
    pub version: u32,
    pub selection: SelectionProof,
    pub selector: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<crate::RunId>,
    pub ran_at: Timestamp,
    pub read_position: ReadPosition,
    /// The work the daemon had not finished when this was written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<crate::missing::Missing>,
    pub counts: Counts,
    pub flags: Flags,
    pub enabled_alternates: Vec<String>,
    pub author: Author,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incomplete: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inventory: Option<FileDescriptor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coverage: Vec<crate::read::OmissionCount>,
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    pub sessions: u64,
    pub messages: u64,
    pub documents: u64,
    pub events: u64,
    pub links: u64,
    pub authored: u64,
    #[serde(default)]
    pub runs: u64,
    pub annotations: u64,
    pub alternates: u64,
    pub alternate_parts: u64,
    pub text_fragments: u64,
    pub blobs: u64,
}
impl Counts {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Flags {
    pub format: Format,
    pub with_blobs: bool,
    pub read: crate::read::ReadOptions,
}

crate::stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Format {
        Json => "json",
        Jsonl => "jsonl",
        Markdown => "markdown",
        Html => "html",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FileDescriptor {
    pub path: String,
    pub hash: BlobHash,
    pub size: u64,
}

/// The primary manifest-bearing file and inventory itself are not inventory
/// members: including either would make the pinned hashes recursive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InventoryRecord {
    pub kind: MemberKind,
    #[serde(rename = "ref", default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    pub file: FileDescriptor,
}

crate::stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum MemberKind {
        Records => "records",
        Rendered => "rendered",
        Blob => "blob",
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SessionRecord {
    #[serde(rename = "ref")]
    pub reference: String,
    pub commit: u64,
    pub session: Session,
    /// Sources exist independently of the selected messages and provider links.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub copy_sources: Vec<CopyDeclaration>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CopyDeclaration {
    pub run: CopyRun<PrefixSource>,
    /// Number of witnesses known in the original reading, including any the
    /// bundle did not select. Zero can record a genuinely empty list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_members: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MessageRecord {
    #[serde(rename = "ref")]
    pub reference: String,
    /// Immutable admission of the selected source body; metadata sidecars
    /// are covered by the enclosing read snapshot's `missing` list.
    pub commit: u64,
    /// Physical session of the projected message and its order. The
    /// selected source body can have been stated in another session.
    pub owner: crate::SessionId,
    /// Snapshot ordinal over the canonical, unfiltered physical session's full
    /// display order, including native ordering ties. Subsets never renumber it;
    /// it is independent of native counters, commit order and local byte extents.
    pub order: u64,
    /// Identity of the complete source value, unchanged by view filter.
    pub source_version: BlobHash,
    /// Original source cardinality; absent positions are unavailable or omitted.
    pub block_count: u64,
    /// Original source positions aligned to `message.blocks`.
    pub block_ordinals: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub injections: Vec<crate::injection::InjectionEvidence>,
    /// Attachment provenance is independent of the source message value and hash.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bindings: Vec<crate::attachment_binding::AttachmentBinding>,
    /// Exact inherited membership streams beside its message, without growing
    /// the session header or changing the source message's identity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub copied_for: Vec<CopiedFor>,
    pub message: Message,
}

#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct CopiedFor {
    pub run: CopyRun<PrefixSource>,
    pub position: [u64; 2],
    /// Digest of the selected block layout for which a restatement proved
    /// agreement. A witness is never itself a message statement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agreeing_blocks: Option<BlobHash>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DocumentRecord {
    #[serde(rename = "ref")]
    pub reference: String,
    pub commit: u64,
    pub document: Document,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LinkRecord {
    #[serde(rename = "ref")]
    pub reference: String,
    pub commit: u64,
    pub link: Link,
    /// The copy hint on the recorded link, distinct from the effective value
    /// shown in `link.copies_prefix` when other sources observe copies.
    pub recorded_copy: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BlobRecord {
    #[serde(rename = "ref")]
    pub reference: String,
    pub file: FileDescriptor,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AlternateRecord {
    #[serde(rename = "ref")]
    pub reference: String,
    pub commit: u64,
    pub alternate: crate::Alternate,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imports: Vec<crate::authored::ImportAttribution>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AlternatePartRecord {
    #[serde(rename = "ref")]
    pub reference: String,
    pub commit: u64,
    pub part: crate::AlternatePart,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imports: Vec<crate::authored::ImportAttribution>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AuthoredRecord {
    #[serde(rename = "ref")]
    pub reference: String,
    pub commit: u64,
    pub prepared: crate::authored::PreparedRequest,
}

/// A stream starts with exactly one manifest. All remaining values are
/// independently staged and validated before the receiving archive writes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(
    tag = "record",
    content = "data",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum Record {
    Manifest(Box<Manifest>),
    Session(SessionRecord),
    Message(Box<MessageRecord>),
    Event(InputEventRecord),
    Link(LinkRecord),
    Document(DocumentRecord),
    Authored(Box<AuthoredRecord>),
    Annotation(Box<crate::annotation::AnnotationRecord>),
    Alternate(AlternateRecord),
    AlternatePart(AlternatePartRecord),
    /// A received source observation retained with the original bundle.
    TextFragment(Box<TextFragmentRecord>),
    Blob(BlobRecord),
}

impl Record {
    pub fn reference(&self) -> Option<&str> {
        Some(match self {
            Self::Manifest(_) => return None,
            Self::Session(r) => &r.reference,
            Self::Message(r) => &r.reference,
            Self::Event(r) => &r.reference,
            Self::Link(r) => &r.reference,
            Self::Document(r) => &r.reference,
            Self::Authored(r) => &r.reference,
            Self::Annotation(r) => &r.reference,
            Self::Alternate(r) => &r.reference,
            Self::AlternatePart(r) => &r.reference,
            Self::TextFragment(r) => &r.reference,
            Self::Blob(r) => &r.reference,
        })
    }

    pub fn commit(&self) -> Option<u64> {
        Some(match self {
            Self::Manifest(_) | Self::Blob(_) | Self::Annotation(_) => return None,
            Self::Session(r) => r.commit,
            Self::Message(r) => r.commit,
            Self::Event(r) => r.commit,
            Self::Link(r) => r.commit,
            Self::Document(r) => r.commit,
            Self::Authored(r) => r.commit,
            Self::Alternate(r) => r.commit,
            Self::AlternatePart(r) => r.commit,
            Self::TextFragment(r) => r.commit,
        })
    }

    pub fn validate(&self) -> Result<(), BundleError> {
        match self {
            Self::Manifest(r) => r.validate(),
            Self::Session(r) => r.validate(),
            Self::Message(r) => r.validate(),
            Self::Event(r) => r.validate(),
            Self::Link(r) => r.validate(),
            Self::Document(r) => r.validate(),
            Self::Authored(r) => {
                if r.reference != format!("request:{}", r.prepared.request.id) {
                    return Err(BundleError::ReferenceMismatch);
                }
                Ok(())
            }
            Self::Annotation(r) => {
                if r.reference != r.annotation.reference().to_string() {
                    return Err(BundleError::ReferenceMismatch);
                }
                r.annotation
                    .validate()
                    .map_err(|error| BundleError::Annotation(error.to_string()))?;
                Ok(())
            }
            Self::Alternate(r) => {
                let printed = crate::Reference::Alternate {
                    revision: crate::RevisionReference::exact(
                        r.alternate.root.clone(),
                        r.alternate.id.clone(),
                    ),
                    part: None,
                };
                if r.reference != printed.to_string() {
                    return Err(BundleError::ReferenceMismatch);
                }
                Ok(())
            }
            Self::AlternatePart(r) => {
                // Matching root/revision and part ordinals is a staged package
                // relation: a part need not follow its header in the stream.
                if r.part.alternate.is_empty() || r.reference.is_empty() {
                    return Err(BundleError::ReferenceMismatch);
                }
                Ok(())
            }
            Self::TextFragment(r) => r.validate().map_err(BundleError::from),
            Self::Blob(r) => r.validate(),
        }
    }
}

/// Projection metadata transported through parse and primary projection. It
/// describes selected content without changing the canonical source identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShownBlocks {
    pub source_version: BlobHash,
    pub block_count: u64,
    pub block_ordinals: Vec<u64>,
}

/// One original source claim carried through a bundle. The receiving
/// archive keeps its actual local bundle input and chain separately.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct StatedSource {
    pub input: String,
    pub source: String,
    pub source_chain: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_start: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_end: Option<u64>,
}

/// A stable event identity and all original claims for the selected
/// source reading. Equal imports union claims rather than dropping one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportedEventIdentity {
    pub id: String,
    pub sources: Vec<StatedSource>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InputEventRecord {
    #[serde(rename = "ref")]
    pub reference: String,
    pub commit: u64,
    pub identity: ImportedEventIdentity,
    pub event: Event,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BundleError {
    #[error("invalid annotation: {0}")]
    Annotation(String),
    #[error(transparent)]
    TextFragment(#[from] TextFragmentError),
    #[error("not a current Polylogue bundle (format {0:?})")]
    WrongFormat(String),
    #[error(
        "Polylogue bundle version {found} is unsupported; this build reads only version {VERSION}"
    )]
    UnsupportedVersion { found: u32 },
    #[error("a fixed read requires at least one reference and cannot contain a query")]
    InvalidFixedSelection,
    #[error("fixed read identity does not match its ordered references")]
    SelectionIdentityMismatch,
    #[error("cannot encode a fixed read population: {0}")]
    SelectionEncoding(String),
    #[error("bundle read position is invalid")]
    InvalidPosition,
    #[error("bundle declares blob records while with_blobs is false")]
    BlobFlagMismatch,
    #[error("invalid bundle read options: {0}")]
    ReadOptions(#[from] crate::read::ReadError),
    #[error("bundle member path is not a canonical relative path")]
    InvalidPath,
    #[error("bundle record reference does not match its record identity")]
    ReferenceMismatch,
    #[error("invalid session relationship: {0}")]
    InvalidLink(&'static str),
    #[error("invalid copied history observation")]
    InvalidCopy,
    #[error("message placement and body must belong to the message's origin")]
    InvalidMessagePlacement,
    #[error("block selection has invalid original block positions")]
    InvalidBlockSelection,
    #[error("hook injection does not match its source message or field")]
    InvalidInjectionEvidence,
    #[error("attachment binding does not match its message source slot or stated source")]
    InvalidAttachmentBinding,
    #[error("complete message content does not match its source version")]
    SourceVersionMismatch,
    #[error("partial message observations conflict at the same source version")]
    BlockSelectionConflict,
    #[error("cannot encode canonical message content: {0}")]
    CanonicalMessage(String),
    #[error("invalid source time accuracy: {0}")]
    Time(#[from] crate::TimeAccuracyError),
    #[error("invalid event identity or original stated source")]
    InvalidEventIdentity,
    #[error("event reference does not name its imported identity")]
    EventReferenceMismatch,
    #[error("event after a message has no session")]
    InvalidEventAssociation,
}

impl StatedSource {
    pub fn validate(&self) -> Result<(), BundleError> {
        if self.input.is_empty()
            || self.source.is_empty()
            || self.source_chain < 1
            || self.source_start.is_some() != self.source_end.is_some()
            || self
                .source_start
                .zip(self.source_end)
                .is_some_and(|(a, b)| a > b)
        {
            return Err(BundleError::InvalidEventIdentity);
        }
        Ok(())
    }
}

impl ImportedEventIdentity {
    pub fn validate(&self) -> Result<(), BundleError> {
        if self.id.is_empty() || self.sources.is_empty() {
            return Err(BundleError::InvalidEventIdentity);
        }
        self.sources.iter().try_for_each(StatedSource::validate)
    }

    pub fn canonicalize(&mut self) {
        self.sources.sort();
        self.sources.dedup();
    }
}

impl InputEventRecord {
    pub fn validate(&self) -> Result<(), BundleError> {
        self.identity.validate()?;
        self.event.time_accuracy().validate(self.event.at)?;
        if self.reference != format!("event:{}", self.identity.id) {
            return Err(BundleError::EventReferenceMismatch);
        }
        if self.event.session.is_none() && self.event.after.is_some() {
            return Err(BundleError::InvalidEventAssociation);
        }
        Ok(())
    }
}

impl Manifest {
    pub fn from_snapshot(
        snapshot: ReadSnapshot,
        counts: Counts,
        flags: Flags,
        inventory: Option<FileDescriptor>,
    ) -> Self {
        Self {
            format: FORMAT.into(),
            version: VERSION,
            selection: snapshot.selection,
            selector: snapshot.selector,
            execution: snapshot.execution,
            ran_at: snapshot.ran_at,
            read_position: snapshot.read_position,
            missing: snapshot.missing,
            enabled_alternates: snapshot.enabled_alternates,
            author: snapshot.author,
            notes: snapshot.notes,
            incomplete: snapshot.incomplete,
            counts,
            flags,
            inventory,
            coverage: Vec::new(),
        }
    }

    pub fn check_version(format: &str, version: u32) -> Result<(), BundleError> {
        if format != FORMAT {
            return Err(BundleError::WrongFormat(format.into()));
        }
        if version != VERSION {
            return Err(BundleError::UnsupportedVersion { found: version });
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), BundleError> {
        Self::check_version(&self.format, self.version)?;
        self.selection.validate()?;
        if self.read_position.index_instance.is_empty()
            || self.read_position.index < 0
            || self.read_position.inputs < 0
            || self.read_position.authored < 0
            || self.read_position.queries < 0
        {
            return Err(BundleError::InvalidPosition);
        }
        if self.counts.blobs > 0 && !self.flags.with_blobs {
            return Err(BundleError::BlobFlagMismatch);
        }
        self.flags.read.validate()?;
        if let Some(inventory) = &self.inventory {
            inventory.validate()?;
        }
        Ok(())
    }
}

impl FileDescriptor {
    pub fn validate(&self) -> Result<(), BundleError> {
        if self.path.is_empty()
            || self.path.contains(['\\', '\0'])
            || self
                .path
                .split('/')
                .any(|part| part.is_empty() || part == "." || part == "..")
        {
            return Err(BundleError::InvalidPath);
        }
        Ok(())
    }
}

impl SessionRecord {
    pub fn validate(&self) -> Result<(), BundleError> {
        if self.reference != format!("session:{}", self.session.id) {
            return Err(BundleError::ReferenceMismatch);
        }
        self.session
            .time_accuracy()
            .validate(self.session.started)?;
        for copy in &self.copy_sources {
            validate_copy_run(&copy.run)?;
            if copy.run.child != self.session.id {
                return Err(BundleError::InvalidCopy);
            }
        }
        Ok(())
    }
}

fn validate_copy_run(run: &CopyRun<PrefixSource>) -> Result<(), BundleError> {
    if run.parent == run.child || run.source.input.is_empty() || run.source.parse_version.is_empty()
    {
        return Err(BundleError::InvalidCopy);
    }
    Ok(())
}

impl MessageRecord {
    pub fn validate(&self) -> Result<(), BundleError> {
        if self.reference != crate::Reference::Message(self.message.id.clone()).to_string() {
            return Err(BundleError::ReferenceMismatch);
        }
        if self.owner.origin() != self.message.id.origin()
            || self.message.session.origin() != self.message.id.origin()
        {
            return Err(BundleError::InvalidMessagePlacement);
        }
        self.message.time_accuracy().validate(self.message.at)?;
        self.block_selection().validate(self.message.blocks.len())?;
        for copy in &self.copied_for {
            validate_copy_run(&copy.run)?;
            if copy.agreeing_blocks.is_some() && copy.run.mode != CopyMode::Restated {
                return Err(BundleError::InvalidCopy);
            }
        }
        for injection in &self.injections {
            injection.validate_for(&self.message.id, &self.block_selection())?;
        }
        crate::attachment_binding::validate_record(self)?;
        if self.is_complete()
            && self
                .message
                .content_hash()
                .map_err(|e| BundleError::CanonicalMessage(e.to_string()))?
                != self.source_version
        {
            return Err(BundleError::SourceVersionMismatch);
        }
        Ok(())
    }

    pub fn block_selection(&self) -> ShownBlocks {
        ShownBlocks {
            source_version: self.source_version,
            block_count: self.block_count,
            block_ordinals: self.block_ordinals.clone(),
        }
    }

    pub fn is_complete(&self) -> bool {
        self.block_count == self.block_ordinals.len() as u64
    }
}

impl ShownBlocks {
    pub fn validate(&self, selected_blocks: usize) -> Result<(), BundleError> {
        if self.block_ordinals.len() != selected_blocks
            || self
                .block_ordinals
                .iter()
                .any(|&index| index >= self.block_count)
            || self
                .block_ordinals
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
        {
            return Err(BundleError::InvalidBlockSelection);
        }
        Ok(())
    }
}

impl ShownBlocks {
    /// Distinct source versions stay distinct. Compatible views of one
    /// version union original positions; an overlap must contain equal blocks.
    pub fn merge(
        &self,
        message: &Message,
        other: &Self,
        other_message: &Message,
    ) -> Result<Option<(Message, Self)>, BundleError> {
        self.validate(message.blocks.len())?;
        other.validate(other_message.blocks.len())?;
        if self.source_version != other.source_version {
            return Ok(None);
        }
        let mut header = message.clone();
        header.blocks.clear();
        let mut other_header = other_message.clone();
        other_header.blocks.clear();
        if header != other_header || self.block_count != other.block_count {
            return Err(BundleError::BlockSelectionConflict);
        }
        let mut blocks = std::collections::BTreeMap::new();
        for (index, block) in self
            .block_ordinals
            .iter()
            .zip(&message.blocks)
            .chain(other.block_ordinals.iter().zip(&other_message.blocks))
        {
            if let Some(previous) = blocks.insert(*index, block.clone())
                && previous != *block
            {
                return Err(BundleError::BlockSelectionConflict);
            }
        }
        let ordinals = blocks.keys().copied().collect();
        header.blocks = blocks.into_values().collect();
        let selection = Self {
            source_version: self.source_version,
            block_count: self.block_count,
            block_ordinals: ordinals,
        };
        if selection.block_ordinals.len() as u64 == selection.block_count
            && header
                .content_hash()
                .map_err(|e| BundleError::CanonicalMessage(e.to_string()))?
                != selection.source_version
        {
            return Err(BundleError::SourceVersionMismatch);
        }
        Ok(Some((header, selection)))
    }
}

impl DocumentRecord {
    pub fn validate(&self) -> Result<(), BundleError> {
        if self.reference != format!("document:{}", self.document.id) {
            return Err(BundleError::ReferenceMismatch);
        }
        self.document
            .time_accuracy()
            .validate(self.document.source_time)?;
        Ok(())
    }
}

impl LinkRecord {
    pub fn reference(link: &Link) -> String {
        format!("link:{}", link.selection_tag())
    }
    pub fn validate(&self) -> Result<(), BundleError> {
        self.link.validate().map_err(BundleError::InvalidLink)?;
        if self.recorded_copy && !self.link.copies_prefix {
            return Err(BundleError::InvalidLink(
                "the recorded copy hint must be effective",
            ));
        }
        if self.reference != Self::reference(&self.link) {
            return Err(BundleError::ReferenceMismatch);
        }
        Ok(())
    }
}

impl BlobRecord {
    pub fn validate(&self) -> Result<(), BundleError> {
        if self.reference != format!("blob:{}", self.file.hash) {
            return Err(BundleError::ReferenceMismatch);
        }
        self.file.validate()
    }
}

#[cfg(test)]
mod tests;
