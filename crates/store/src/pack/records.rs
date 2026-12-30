//! The records a pack's groups hold, one per line.

use super::{GroupKind, malformed};
use crate::Result;
use crate::paths::HomePaths;
use polylogue_model::BlobHash;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// One record, as its line states it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Record {
    Entry(Box<Entry>),
    Container(Container),
    Member(Member),
    Body(Body),
    External(External),
    Request(Request),
    Annotation(Annotation),
    Query(Query),
    Run(Run),
    Vector(Vector),
    QueryVector(QueryVector),
    VectorFailure(VectorFailure),
    ProviderCall(ProviderCall),
    Conflict(Conflict),
    Blob(CatalogBlob),
}

/// A record whose identity the exporting archive holds with other content.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Conflict {
    pub record: Box<Record>,
}

/// Which archive recorded something, and its sequence number there.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EntryId(pub String, pub i64);

fn witness(id: &str) -> bool {
    id.len() == 32
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
}

impl EntryId {
    /// The qualified name is independent of who saw the fork first.
    pub(super) fn qualified(&self, hash: BlobHash) -> Self {
        Self(format!("fork:{}:{hash}:{}", self.1, self.0), 1)
    }

    pub(super) fn unqualified(&self) -> Self {
        self.original().map_or_else(|| self.clone(), |(id, _)| id)
    }

    pub(crate) fn original(&self) -> Option<(Self, BlobHash)> {
        let mut parts = self.0.strip_prefix("fork:")?.splitn(3, ':');
        let sequence: i64 = parts.next()?.parse().ok()?;
        let hash = BlobHash::parse(parts.next()?).ok()?;
        let recorder = parts.next()?;
        (self.1 == 1 && sequence > 0 && !recorder.is_empty())
            .then(|| (Self(recorder.into(), sequence), hash))
    }
}

impl std::fmt::Display for EntryId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "entry {} of {}", self.1, self.0)
    }
}

/// What one acquisition established.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub recorder: String,
    /// Identity of the original commit, never that of the import.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    /// For an append, the revision supplying the prefix. For a look, the
    /// revision seen. A chain alone cannot distinguish divergent prefixes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<(EntryId, Option<String>, BlobHash)>,
    /// 1, 2, ... without gaps in its recorder.
    pub sequence: i64,
    /// Microseconds on the recorder's clock, raised where needed so that it
    /// increases among the entries of one input. It is also the number of the revision
    /// the entry makes, which is why every archive numbers it alike.
    pub stamp: i64,
    pub input: InputName,
    pub step: Step,
    pub place: Option<PlaceSeen>,
    pub order: Order,
    pub made: Option<Made>,
    /// A blob of JSON lines that say where each range of this step's bytes
    /// was found, when that is not `place`.
    pub sources: Option<BlobHash>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputName {
    pub id: String,
    pub origin: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Order {
    /// The bytes stand in the order they were recorded in.
    Recorded,
    /// Their own order is lost, and a rule put them in this one.
    Assigned,
}

/// The program that wrote a stream which is not evidence as captured.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Made {
    pub by: String,
    pub recipe: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Step {
    First(StepBytes),
    Imported(StepBytes),
    Appended(StepBytes),
    Rewritten(StepBytes),
    /// Found again holding `length` bytes of what `revision` held.
    Seen {
        revision: EntryId,
        length: u64,
    },
    /// Gone from its place.
    Gone {
        revision: EntryId,
    },
}

/// Bytes `[offset, length)` of a chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepBytes {
    /// The entry that started the chain; it may be another recorder's.
    pub chain: EntryId,
    pub offset: u64,
    /// The chain's length after this step.
    pub length: u64,
    pub extents: Vec<Extent>,
    /// How many bytes had been compared whole when only the end was; null
    /// when all were.
    pub compared: Option<u64>,
}

/// A range of a blob: its hash, the first byte and the length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Extent(pub BlobHash, pub u64, pub u64);

/// Where and when an entry's bytes were found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlaceSeen {
    pub machine: String,
    pub host: Option<String>,
    pub path_b64: String,
    pub device: Option<i64>,
    pub inode: Option<i64>,
    pub length: Option<i64>,
    pub mtime_ns: Option<i64>,
    pub ctime_ns: Option<i64>,
    /// Unix ms.
    pub seen_at: i64,
    /// How the file was read, when not as it is: its encoding, or a
    /// database's log.
    pub reading: Option<serde_json::Value>,
    /// The import it came by.
    pub import: Option<serde_json::Value>,
}

/// One container file that was imported, recorded without its bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Container {
    pub hash: BlobHash,
    pub format: String,
    pub length: u64,
    pub members: u64,
}

/// One member of a container, in the container's own order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    pub container: BlobHash,
    pub position: u64,
    pub path_b64: String,
    /// file | directory | container
    pub holds: String,
    pub length: Option<u64>,
    pub stored_length: Option<u64>,
    pub checksum: Option<String>,
    pub modified_at: Option<i64>,
    pub input: Option<String>,
    pub nested: Option<BlobHash>,
}

/// A body kept by its hash, which is one whole blob. It is never parsed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Body {
    pub hash: BlobHash,
}

/// An original the pack relies on and does not carry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct External {
    /// A required revision supplies bytes for this pack. Other external
    /// records describe omissions which can be resolved after import.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub required: bool,
    pub input: String,
    pub origin: String,
    pub length: u64,
    pub hash: Option<BlobHash>,
    pub reason: String,
}

/// One authored request with its outcome and what it wrote. Importing it
/// writes the same rows; nothing in it is resolved, sent or run again.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub id: String,
    pub prepared: serde_json::Value,
}

/// An annotation that no request here wrote, or that imports carried, with
/// those imports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Annotation {
    pub id: String,
    pub fact: serde_json::Value,
    pub imports: Vec<serde_json::Value>,
}

/// One query, named by the hash of its normal form.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Query {
    pub id: String,
    pub object: serde_json::Value,
}

/// One run of a query or a read: its start, its end, or both.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub id: String,
    pub run: Option<serde_json::Value>,
    pub outcome: Option<serde_json::Value>,
}

/// One paid vector of one chunk of a text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Vector {
    pub text_hash: BlobHash,
    pub embedding_key: String,
    pub chunk: i64,
    pub chunk_chars: i64,
    pub dims: i64,
    /// Little-endian f32 values, in a blob that holds nothing else.
    pub values: Extent,
    pub embedded_at: i64,
}

/// The paid vector of one query text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QueryVector {
    pub text_hash: BlobHash,
    pub embedding_key: String,
    pub values: Extent,
    pub embedded_at: i64,
}

/// A text the provider permanently refused.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VectorFailure {
    pub text_hash: BlobHash,
    pub embedding_key: String,
    pub error: String,
    pub failed_at: i64,
}

/// One request sent to a paid provider, by the archive that sent it and its
/// number there.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderCall {
    pub recorder: String,
    pub sequence: i64,
    pub sent_at: i64,
    pub provider: String,
    pub model: String,
    pub input_type: String,
    pub inputs: i64,
    pub tokens: i64,
    pub reported: bool,
    pub free_tokens: i64,
    pub cost_nusd: i64,
}

/// Where one blob of this file is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogBlob {
    pub blob: BlobHash,
    pub offset: u64,
    pub stored: u64,
    pub length: u64,
    pub index: BlobHash,
    pub encoded: BlobHash,
}

impl CatalogBlob {
    pub fn place(&self) -> super::Place {
        super::Place {
            offset: self.offset,
            stored: self.stored,
            length: self.length,
            index: self.index,
            encoded: self.encoded,
        }
    }
}

impl Record {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Entry(_) => "entry",
            Self::Container(_) => "container",
            Self::Member(_) => "member",
            Self::Body(_) => "body",
            Self::External(_) => "external",
            Self::Request(_) => "request",
            Self::Annotation(_) => "annotation",
            Self::Query(_) => "query",
            Self::Run(_) => "run",
            Self::Vector(_) => "vector",
            Self::QueryVector(_) => "query_vector",
            Self::VectorFailure(_) => "vector_failure",
            Self::ProviderCall(_) => "provider_call",
            Self::Conflict(_) => "conflict",
            Self::Blob(_) => "blob",
        }
    }

    /// What names the record among its kind.
    pub fn identity(&self) -> String {
        match self {
            Self::Entry(entry) => entry.id().to_string(),
            Self::Container(container) => container.hash.to_string(),
            Self::Member(member) => format!("{}:{}", member.container, member.position),
            Self::Body(body) => body.hash.to_string(),
            Self::External(External {
                required: true,
                input,
                hash: Some(hash),
                ..
            }) => format!("{input} {hash}"),
            Self::External(external) => external.input.clone(),
            Self::Request(request) => request.id.clone(),
            Self::Annotation(annotation) => annotation.id.clone(),
            Self::Query(query) => query.id.clone(),
            Self::Run(run) => run.id.clone(),
            Self::Vector(vector) => format!(
                "{} {} {}/{}",
                vector.text_hash, vector.embedding_key, vector.chunk, vector.chunk_chars
            ),
            Self::QueryVector(vector) => format!("{} {}", vector.text_hash, vector.embedding_key),
            Self::VectorFailure(failure) => {
                format!("{} {}", failure.text_hash, failure.embedding_key)
            }
            Self::ProviderCall(call) => format!("call {} of {}", call.sequence, call.recorder),
            Self::Conflict(conflict) => conflict.record.identity(),
            Self::Blob(blob) => blob.blob.to_string(),
        }
    }

    /// The group its line belongs in: that of the file that keeps it.
    pub fn group(&self) -> GroupKind {
        match self {
            Self::Entry(_)
            | Self::Container(_)
            | Self::Member(_)
            | Self::Body(_)
            | Self::External(_)
            | Self::Conflict(_) => GroupKind::Inputs,
            Self::Request(_) | Self::Annotation(_) => GroupKind::Authored,
            Self::Query(_) | Self::Run(_) => GroupKind::Queries,
            Self::Vector(_)
            | Self::QueryVector(_)
            | Self::VectorFailure(_)
            | Self::ProviderCall(_) => GroupKind::Vectors,
            Self::Blob(_) => GroupKind::Catalog,
        }
    }

    /// The blob ranges it names, and the blobs it names whole.
    pub(crate) fn blobs(&self) -> (&[Extent], Option<BlobHash>) {
        match self {
            Self::Entry(entry) => (
                entry.step.bytes().map_or(&[][..], |bytes| &bytes.extents),
                entry.sources,
            ),
            Self::Body(body) => (&[], Some(body.hash)),
            Self::Conflict(conflict) => conflict.record.blobs(),
            Self::Vector(vector) => (std::slice::from_ref(&vector.values), None),
            Self::QueryVector(vector) => (std::slice::from_ref(&vector.values), None),
            Self::Container(_)
            | Self::Member(_)
            | Self::External(_)
            | Self::Request(_)
            | Self::Annotation(_)
            | Self::Query(_)
            | Self::Run(_)
            | Self::VectorFailure(_)
            | Self::ProviderCall(_)
            | Self::Blob(_) => (&[], None),
        }
    }

    /// Refuses what this record alone shows to be wrong.
    pub(crate) fn check(&self, name: &str) -> Result<()> {
        match self {
            Self::Entry(entry) => entry.check(name),
            Self::Member(member) => bytes_of(&member.path_b64, name).map(drop),
            Self::Request(request) => request.prepared(name).map(drop),
            Self::Annotation(annotation) => annotation.parts(name).map(drop),
            Self::Query(query) => query.object(name).map(drop),
            Self::Run(run) => run.parts(name).map(drop),
            Self::Vector(vector) => vector.check(name),
            Self::QueryVector(vector) => vector.check(name),
            Self::VectorFailure(failure) => named(&failure.embedding_key, name),
            Self::ProviderCall(call) => call.check(name),
            Self::Conflict(conflict) => match &*conflict.record {
                Self::Conflict(_) | Self::Blob(_) => {
                    Err(malformed(name, "a conflict is about a record of evidence"))
                }
                record => record.check(name),
            },
            Self::Container(_) | Self::Body(_) | Self::External(_) | Self::Blob(_) => Ok(()),
        }
    }
}

fn named(embedding_key: &str, name: &str) -> Result<()> {
    if embedding_key.is_empty() {
        return Err(malformed(name, "it names no embedding key"));
    }
    Ok(())
}

/// Refuses values that are not whole four-byte numbers.
fn check_values(Extent(_, start, length): &Extent, name: &str) -> Result<()> {
    if *length == 0 || start % 4 != 0 || length % 4 != 0 || start.checked_add(*length).is_none() {
        return Err(malformed(name, "its values are not whole numbers"));
    }
    Ok(())
}

impl Vector {
    fn check(&self, name: &str) -> Result<()> {
        named(&self.embedding_key, name)?;
        check_values(&self.values, name)?;
        if self.chunk < 0 || self.chunk_chars < 1 {
            return Err(malformed(name, "it names no part of a text"));
        }
        if u64::try_from(self.dims)
            .ok()
            .and_then(|dims| dims.checked_mul(4))
            != Some(self.values.2)
        {
            return Err(malformed(
                name,
                "it holds more or fewer values than it states",
            ));
        }
        Ok(())
    }
}

impl QueryVector {
    fn check(&self, name: &str) -> Result<()> {
        named(&self.embedding_key, name)?;
        check_values(&self.values, name)
    }
}

impl ProviderCall {
    fn check(&self, name: &str) -> Result<()> {
        let counts = [self.inputs, self.tokens, self.free_tokens, self.cost_nusd];
        if self.recorder.is_empty()
            || self.sequence < 1
            || !matches!(self.input_type.as_str(), "query" | "document")
            || counts.iter().any(|count| *count < 0)
            || self.free_tokens > self.tokens
        {
            return Err(malformed(name, "it is not a request that was sent"));
        }
        Ok(())
    }
}

impl Step {
    /// The bytes a step added; none when it only looked.
    pub fn bytes(&self) -> Option<&StepBytes> {
        match self {
            Self::First(bytes)
            | Self::Imported(bytes)
            | Self::Appended(bytes)
            | Self::Rewritten(bytes) => Some(bytes),
            Self::Seen { .. } | Self::Gone { .. } => None,
        }
    }

    pub(super) fn bytes_mut(&mut self) -> Option<&mut StepBytes> {
        match self {
            Self::First(bytes)
            | Self::Imported(bytes)
            | Self::Appended(bytes)
            | Self::Rewritten(bytes) => Some(bytes),
            Self::Seen { .. } | Self::Gone { .. } => None,
        }
    }

    pub(super) fn is_append(&self) -> bool {
        matches!(self, Self::Appended(_))
    }
}

impl Entry {
    pub fn id(&self) -> EntryId {
        EntryId(self.recorder.clone(), self.sequence)
    }

    pub(super) fn rename(&mut self, id: EntryId) {
        let own = self.id();
        if let Some(bytes) = self.step.bytes_mut()
            && bytes.chain == own
        {
            bytes.chain = id.clone();
        }
        (self.recorder, self.sequence) = (id.0, id.1);
    }

    /// Stable even when another copy converted the same input again or
    /// stored it under a qualified name. The basis is a separate edge,
    /// so computing this never has to walk back through a long chain.
    pub(super) fn statement(&self) -> Self {
        let mut entry = self.clone();
        if let Some((id, _)) = entry.id().original() {
            (entry.recorder, entry.sequence) = (id.0, id.1);
        }
        let of = match &mut entry.step {
            Step::Seen { revision, .. } | Step::Gone { revision } => revision,
            step => &mut step.bytes_mut().expect("a step that stores").chain,
        };
        if let Some((original, _)) = of.original() {
            *of = original;
        }
        entry.commit = None;
        entry.basis = None;
        entry
    }

    pub(super) fn fingerprint(&self) -> Result<BlobHash> {
        crate::encoding::value_hash(&Record::Entry(Box::new(self.statement()))).map(BlobHash)
    }

    /// Refuses what this entry alone shows to be wrong.
    pub(super) fn check(&self, name: &str) -> Result<()> {
        let wrong = |what: &str| Err(malformed(name, what));
        if self.commit.as_deref().is_some_and(|id| !witness(id))
            || self.basis.as_ref().is_some_and(|(of, id, _)| {
                id.as_deref().is_some_and(|id| !witness(id)) || of.1 < 1 || of == &self.id()
            })
            || (self.recorder.starts_with("fork:")
                && (self.id().original().is_none_or(|(of, hash)| {
                    of.0.starts_with("fork:") || of.qualified(hash) != self.id()
                }) || self.id().original().map(|(_, hash)| hash) != Some(self.fingerprint()?)))
        {
            return wrong("invalid originating commit or fork name");
        }
        if self.sequence < 1 || self.stamp < 1 {
            return wrong("a sequence number and a stamp start at 1");
        }
        if self.recorder.is_empty() || self.input.id.is_empty() {
            return wrong("it names no recorder or no input");
        }
        if let Some(place) = &self.place {
            bytes_of(&place.path_b64, name)?;
        }
        let Some(bytes) = self.step.bytes() else {
            return if self.place.is_none() {
                wrong("a look at a place names the place")
            } else {
                Ok(())
            };
        };
        if bytes.offset > bytes.length
            || tiled(&bytes.extents) != bytes.length.checked_sub(bytes.offset)
        {
            return wrong("its extents do not fill its range");
        }
        if i64::try_from(bytes.length).is_err() {
            return wrong("a length is out of range");
        }
        if bytes
            .compared
            .is_some_and(|compared| compared > bytes.length)
        {
            return wrong("more bytes were compared than there are");
        }
        let starts = bytes.chain == self.id();
        let fits = match &self.step {
            // A file found at another place can hold an earlier chain's exact
            // bytes, as a rewrite can. Neither adds any.
            Step::First(_) | Step::Rewritten(_) => starts || bytes.extents.is_empty(),
            // An import is named by its bytes, so a second one is only seen.
            Step::Imported(_) => starts,
            Step::Appended(_) => !starts,
            Step::Seen { .. } | Step::Gone { .. } => false,
        };
        if !fits || (starts && bytes.offset != 0) {
            return wrong("its chain does not fit its kind");
        }
        Ok(())
    }
}

/// The bytes the extents hold together; none if one is empty or they overflow.
pub(super) fn tiled(extents: &[Extent]) -> Option<u64> {
    extents
        .iter()
        .try_fold(0u64, |sum, Extent(_, start, length)| {
            start.checked_add(*length)?;
            (*length > 0).then(|| sum.checked_add(*length))?
        })
}

pub(crate) fn bytes_of(text: &str, name: &str) -> Result<Vec<u8>> {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD
        .decode(text)
        .map_err(|error| malformed(name, format!("a path is not base64: {error}")))
}

impl External {
    /// A file can be split into many stored extents. A path or length match
    /// alone cannot identify the original revision.
    pub(crate) fn present(
        &self,
        conn: &Connection,
        paths: &HomePaths,
        blobs: &Arc<crate::blobs::Blobs>,
    ) -> Result<bool> {
        let Some(hash) = self.hash else {
            return Ok(false);
        };
        let mut revisions = conn.prepare_cached(
            "SELECT DISTINCT r.chain FROM inputs.revision r JOIN inputs.input i ON i.id=r.input
         WHERE r.input=?1 AND i.origin=?2 AND r.length=?3",
        )?;
        let mut rows = revisions.query(params![self.input, self.origin, self.length])?;
        while let Some(row) = rows.next()? {
            let stored = crate::blobs::StoredChain::load_on(
                conn,
                &paths.inputs_db(),
                &self.input,
                row.get(0)?,
                0..self.length,
            )?;
            let (actual, size) = BlobHash::of_reader(stored.reader(Arc::clone(blobs)))?;
            if size == self.length && actual == hash {
                return Ok(true);
            }
        }
        Ok(false)
    }
}
