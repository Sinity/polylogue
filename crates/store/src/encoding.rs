//! Encoding of database row bodies. Original-input blob encoding belongs to `blobs`.

use crate::{Result, StoreError};
use polylogue_model::{
    BlobHash, Block, Document, DocumentId, Event, Message, StoredField, Timestamp,
    bundle::ShownBlocks,
};
use serde::{Serialize, de::DeserializeOwned};
use std::cell::RefCell;
use std::io::Read;
use std::sync::LazyLock;

pub(crate) mod bytes_as_text;

// Fast row-body compression; the format remains readable across compression levels.
const LEVEL: i32 = 1;

// Fixed for one index instance. Archive rows use pack_bytes
// below; only RowPacker may introduce dictionary frames.
const ROW_DICTIONARY: &[u8] = include_bytes!("encoding/rows.dict");
static ROW_ENCODER: LazyLock<zstd::dict::EncoderDictionary<'static>> =
    LazyLock::new(|| zstd::dict::EncoderDictionary::copy(ROW_DICTIONARY, LEVEL));
static ROW_DECODER: LazyLock<zstd::dict::DecoderDictionary<'static>> =
    LazyLock::new(|| zstd::dict::DecoderDictionary::copy(ROW_DICTIONARY));

// Codec contexts are reused by each thread: creating one per call cost more
// than packing a typical row.
thread_local! {
    static PLAIN_PACKER: RefCell<Option<zstd::bulk::Compressor<'static>>> =
        const { RefCell::new(None) };
    static PLAIN_UNPACKER: RefCell<Option<zstd::bulk::Decompressor<'static>>> =
        const { RefCell::new(None) };
    static ROW_UNPACKER: RefCell<Option<zstd::bulk::Decompressor<'static>>> =
        const { RefCell::new(None) };
}

pub(crate) fn pack_bytes(bytes: &[u8]) -> std::io::Result<Vec<u8>> {
    PLAIN_PACKER.with(|packer| {
        let mut packer = packer.borrow_mut();
        let packer = match &mut *packer {
            Some(packer) => packer,
            empty => empty.insert(zstd::bulk::Compressor::new(LEVEL)?),
        };
        packer.compress(bytes)
    })
}

pub(crate) fn unpack_bytes(packed: &[u8]) -> std::io::Result<Vec<u8>> {
    let dictionary = zstd::zstd_safe::get_dict_id_from_frame(packed).is_some();
    // A frame states its decoded size when it was packed whole; anything
    // else, and a size that does not hold, decodes through the stream path.
    if let Ok(Some(size)) = zstd::zstd_safe::get_frame_content_size(packed)
        && let Ok(size) = usize::try_from(size)
    {
        let unpacker = if dictionary {
            &ROW_UNPACKER
        } else {
            &PLAIN_UNPACKER
        };
        let unpacked = unpacker.with(|unpacker| {
            let mut unpacker = unpacker.borrow_mut();
            let unpacker = match &mut *unpacker {
                Some(unpacker) => unpacker,
                empty => empty.insert(if dictionary {
                    zstd::bulk::Decompressor::with_prepared_dictionary(&ROW_DECODER)?
                } else {
                    zstd::bulk::Decompressor::new()?
                }),
            };
            unpacker.decompress(packed, size)
        });
        if let Ok(bytes) = unpacked
            && bytes.len() == size
        {
            return Ok(bytes);
        }
    }
    if !dictionary {
        return zstd::stream::decode_all(packed);
    }
    let mut decoder = zstd::stream::read::Decoder::with_prepared_dictionary(packed, &ROW_DECODER)?;
    let mut bytes = Vec::new();
    decoder.read_to_end(&mut bytes)?;
    Ok(bytes)
}

pub(crate) fn pack_text(text: &str) -> std::io::Result<Vec<u8>> {
    pack_bytes(text.as_bytes())
}

pub(crate) fn unpack_text(packed: &[u8]) -> Result<String> {
    String::from_utf8(unpack_bytes(packed)?).map_err(StoreError::stored_data)
}

/// Packs source metadata without the index row dictionary.
pub(crate) fn pack_json(value: &impl Serialize) -> Result<Vec<u8>> {
    Ok(pack_bytes(&serde_json::to_vec(value)?)?)
}

/// Source time; SQL milliseconds are only query caches.
pub(crate) fn time_bytes(
    at: Option<Timestamp>,
    accuracy: polylogue_model::TimeAccuracy,
) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec(&(at, accuracy))?)
}

/// A source time as the columns a condition tests (docs/query.md, times):
/// its start in milliseconds, the exclusive end of its period when it is not
/// an instant, and its precision. A second or a minute ends one second or
/// one minute after it starts; a calendar grain without a stated bound has
/// no end the reader's zone may supply, so its end stays unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct TimeColumns {
    pub at: Option<i64>,
    pub until: Option<i64>,
    pub precision: Option<polylogue_model::Precision>,
}

impl TimeColumns {
    pub(crate) fn of(at: Option<Timestamp>, accuracy: polylogue_model::TimeAccuracy) -> Self {
        use polylogue_model::Precision;
        let Some(at) = at else {
            return Self::default();
        };
        // A known time states its precision; one that does not is read as
        // what it most narrowly can be, an instant.
        let precision = accuracy.precision.unwrap_or(Precision::Instant);
        let ceil_ms = |ns: i128| i64::try_from((ns + 999_999).div_euclid(1_000_000)).ok();
        let until = match (precision, accuracy.until) {
            (Precision::Instant, _) => None,
            (_, Some(until)) => ceil_ms(until.unix_ns()),
            (Precision::Second, None) => ceil_ms(at.unix_ns() + 1_000_000_000),
            (Precision::Minute, None) => ceil_ms(at.unix_ns() + 60_000_000_000),
            (_, None) => None,
        };
        let start = at.unix_ms();
        Self {
            at: Some(start),
            // A period shorter than a millisecond is stored as one.
            until: until.map(|until| until.max(start + 1)),
            precision: Some(precision),
        }
    }

    pub(crate) fn precision_name(&self) -> Option<&'static str> {
        self.precision.map(polylogue_model::Precision::as_str)
    }
}

pub(crate) fn read_time(
    row: &rusqlite::Row<'_>,
    column: usize,
) -> rusqlite::Result<(Option<Timestamp>, polylogue_model::TimeAccuracy)> {
    let bytes: Vec<u8> = row.get(column)?;
    serde_json::from_slice(&bytes).map_err(|error| {
        rusqlite::Error::FromSqlConversionFailure(
            column,
            rusqlite::types::Type::Blob,
            Box::new(error),
        )
    })
}

/// One message's identity and content, prepared together before its parsed
/// payloads are released. Its content lies in the content groups prepared
/// with it ([`message_content`]); the writer stores those groups and names
/// the piece, without encoding anything again.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct PreparedMessage {
    /// Only a partial source view needs explicit original block ordinals.
    sparse_blocks: Option<SparseBlocks>,
    /// The message's content hash: its version.
    #[serde(with = "bytes_as_text")]
    pub(crate) hash: [u8; 32],
    /// The hash of the blocks it holds ([`Message::blocks_hash`]); `None`
    /// when it holds none.
    pub(crate) blocks_hash: Option<[u8; 32]>,
    /// Each block's text hash, for a block that keeps its text in `text`.
    pub(crate) texts: Vec<Option<[u8; 32]>>,
    pub(crate) content: crate::content::PieceLocation,
    /// Relative to the message, independent of frame omissions at commit.
    #[serde(skip)]
    pub(crate) pieces: Vec<BlockPiece>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
struct SparseBlocks {
    count: u64,
    ordinals: Vec<u64>,
}

impl PreparedMessage {
    /// Prepares a message holding every block of its version, laying its
    /// content into `packer`.
    pub(crate) fn new(
        message: &mut Message,
        stored: &[polylogue_model::StoredField],
        packer: &mut crate::content::Packer,
    ) -> Result<Self> {
        let hash = message.content_hash()?;
        Self::of(message, hash, None, stored, packer)
    }

    /// Prepares a message holding the blocks `block_selection` names of its
    /// version.
    pub(crate) fn projected(
        message: &mut Message,
        block_selection: &ShownBlocks,
        stored: &[polylogue_model::StoredField],
        packer: &mut crate::content::Packer,
    ) -> Result<Self> {
        Self::projected_with_attachments(message, block_selection, stored, packer, |_| Ok(()))
    }

    /// The imported version authenticates the supplier's blocks. Local
    /// availability affects the stored piece only after that proof.
    pub(crate) fn projected_with_attachments(
        message: &mut Message,
        block_selection: &ShownBlocks,
        stored: &[StoredField],
        packer: &mut crate::content::Packer,
        resolve: impl FnOnce(&mut [Block]) -> Result<()>,
    ) -> Result<Self> {
        block_selection.validate(message.blocks.len())?;
        let complete = block_selection.block_count == message.blocks.len() as u64;
        if complete && message.content_hash()? != block_selection.source_version {
            return Err(polylogue_model::bundle::BundleError::SourceVersionMismatch.into());
        }
        resolve(&mut message.blocks)?;
        let sparse = (!complete).then(|| SparseBlocks {
            count: block_selection.block_count,
            ordinals: block_selection.block_ordinals.clone(),
        });
        Self::of(
            message,
            block_selection.source_version,
            sparse,
            stored,
            packer,
        )
    }

    fn of(
        message: &mut Message,
        hash: BlobHash,
        sparse_blocks: Option<SparseBlocks>,
        stored: &[polylogue_model::StoredField],
        packer: &mut crate::content::Packer,
    ) -> Result<Self> {
        let blocks_hash = message.blocks_hash()?.map(|hash| hash.0);
        let (bytes, pieces) = message_content(message, stored)?;
        let content = packer.add(&bytes)?;
        Ok(Self {
            hash: hash.0,
            blocks_hash,
            texts: text_hashes(&message.blocks),
            sparse_blocks,
            content,
            pieces,
        })
    }

    pub(crate) fn has_all_blocks(&self) -> bool {
        self.sparse_blocks.is_none()
    }

    pub(crate) fn block_index(&self, ordinal: u64) -> Option<usize> {
        match &self.sparse_blocks {
            Some(selection) => selection.ordinals.binary_search(&ordinal).ok(),
            None => usize::try_from(ordinal)
                .ok()
                .filter(|&n| n < self.texts.len()),
        }
    }

    pub(crate) fn selection(&self) -> ShownBlocks {
        let (block_count, block_ordinals) = match &self.sparse_blocks {
            Some(selection) => (selection.count, selection.ordinals.clone()),
            None => (
                self.texts.len() as u64,
                (0..self.texts.len() as u64).collect(),
            ),
        };
        ShownBlocks {
            source_version: BlobHash(self.hash),
            block_count,
            block_ordinals,
        }
    }

    pub(crate) fn layout(&self) -> ParseLayout {
        match &self.sparse_blocks {
            Some(selection) => ParseLayout::Sparse(selection.count, selection.ordinals.clone()),
            None => ParseLayout::Complete(self.texts.len()),
        }
    }
}

/// A complete parse needs only its block count. Partial exports keep the
/// original ordinals they actually state, including holes and large ordinals.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub(crate) enum ParseLayout {
    Complete(usize),
    Sparse(u64, Vec<u64>),
}

impl ParseLayout {
    pub(crate) fn is_complete(&self) -> bool {
        matches!(self, Self::Complete(_))
    }

    pub(crate) fn check_count(&self, blocks: usize) -> Result<()> {
        let count = match self {
            Self::Complete(count) => *count,
            Self::Sparse(_, ordinals) => ordinals.len(),
        };
        if count != blocks {
            return Err(crate::StoreError::stored_data(
                "a message's layout differs from its stored blocks",
            ));
        }
        Ok(())
    }

    pub(crate) fn selection(&self, hash: &[u8]) -> Result<ShownBlocks> {
        match self {
            Self::Complete(count) => Ok(ShownBlocks {
                source_version: source_version(hash)?,
                block_count: *count as u64,
                block_ordinals: (0..*count as u64).collect(),
            }),
            Self::Sparse(count, ordinals) => {
                let selection = ShownBlocks {
                    source_version: source_version(hash)?,
                    block_count: *count,
                    block_ordinals: ordinals.clone(),
                };
                selection.validate(ordinals.len())?;
                Ok(selection)
            }
        }
    }

    pub(crate) fn value(&self) -> Result<rusqlite::types::Value> {
        use rusqlite::types::Value;
        Ok(match self {
            Self::Complete(count) => Value::Integer(crate::ResultExt::or_invalid(
                i64::try_from(*count),
                "a message's block count exceeds SQLite's range",
            )?),
            Self::Sparse(count, ordinals) => Value::Blob(serde_json::to_vec(&(count, ordinals))?),
        })
    }
}

impl rusqlite::types::FromSql for ParseLayout {
    fn column_result(value: rusqlite::types::ValueRef<'_>) -> rusqlite::types::FromSqlResult<Self> {
        use rusqlite::types::{FromSqlError, ValueRef};
        match value {
            ValueRef::Integer(count) => match usize::try_from(count) {
                Ok(size) => Ok(Self::Complete(size)),
                // SQLite needs the offending integer in its typed range error.
                Err(_) => Err(FromSqlError::OutOfRange(count)),
            },
            ValueRef::Blob(bytes) => serde_json::from_slice(bytes)
                .map(|(count, ordinals)| Self::Sparse(count, ordinals))
                .map_err(|error| FromSqlError::Other(Box::new(error))),
            _ => Err(FromSqlError::InvalidType),
        }
    }
}

/// Each block's text hash, for a block that keeps its text in `text`.
pub(crate) fn text_hashes(blocks: &[Block]) -> Vec<Option<[u8; 32]>> {
    blocks
        .iter()
        .map(|block| block_text(block).map(|text| *blake3::hash(text.as_bytes()).as_bytes()))
        .collect()
}

/// A message's content as stored once (docs/archive.md, content): its fields
/// without blocks, then each block with its text moved out and the block's
/// structured value apart from it (empty when it has none), as the parts of
/// one piece ([`crate::content::join_parts`]). A value the parser left in
/// the stored bytes (`stored`) is its marker ([`crate::content::stored_marker`]).
/// The message is given back as it was.
pub(crate) fn message_content(
    message: &mut Message,
    stored: &[polylogue_model::StoredField],
) -> Result<(Vec<u8>, Vec<BlockPiece>)> {
    let blocks = std::mem::take(&mut message.blocks);
    let header = serde_json::to_vec(&*message);
    message.blocks = blocks;
    let mut parts = vec![header?];
    for (n, block) in message.blocks.iter().enumerate() {
        let left: Vec<_> = stored
            .iter()
            .filter(|field| field.block == Some(n as u64))
            .collect();
        if left.is_empty() {
            parts.push(block_bytes(block)?);
        } else {
            let mut body: serde_json::Value = serde_json::from_slice(&block_bytes(block)?)?;
            for field in left {
                crate::content::leave_stored(&mut body, field)?;
            }
            parts.push(serde_json::to_vec(&body)?);
        }
        parts.push(
            block_data(block)
                .map(serde_json::to_vec)
                .transpose()?
                .unwrap_or_default(),
        );
    }
    let (bytes, header) = crate::content::join_parts(&parts);
    let mut start = header + parts[0].len();
    let pieces = parts[1..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[body, data]| {
            let piece = BlockPiece::new(start, body.len(), data.len());
            start += body.len() + data.len();
            piece
        })
        .collect();
    Ok((bytes, pieces))
}

/// Where one block's piece lies in its message's content: its body, then
/// its structured value when it has one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockPiece {
    pub(crate) start: usize,
    pub(crate) length: usize,
    pub(crate) data_length: Option<usize>,
}

impl BlockPiece {
    fn new(start: usize, length: usize, data_length: usize) -> Self {
        Self {
            start,
            length,
            data_length: (data_length > 0).then_some(data_length),
        }
    }
}

/// A message's content read back ([`message_content`]): the message with its
/// texts still moved out, its blocks' structured values restored when `data`,
/// and where each block's piece lies in the content.
pub(crate) fn read_message_content(
    content: &[u8],
    data: bool,
) -> Result<(Message, Vec<BlockPiece>)> {
    let parts = message_parts(content)?;
    let mut message: Message = read_json(&content[parts[0].clone()])?;
    let mut pieces = Vec::with_capacity(parts.len() / 2);
    message.blocks = Vec::with_capacity(parts.len() / 2);
    for pair in parts[1..].as_chunks::<2>().0 {
        let (body, value) = (pair[0].clone(), pair[1].clone());
        let mut block: Block = read_json(&content[body.clone()])?;
        if data && !value.is_empty() {
            set_data(&mut block, read_json(&content[value.clone()])?);
        }
        message.blocks.push(block);
        pieces.push(BlockPiece::new(body.start, body.len(), value.len()));
    }
    Ok((message, pieces))
}

/// The message header and the number of blocks stored with it.
pub(crate) fn read_message_fields(content: &[u8]) -> Result<(Message, usize)> {
    let parts = message_parts(content)?;
    Ok((read_json(&content[parts[0].clone()])?, parts.len() / 2))
}

fn message_parts(content: &[u8]) -> Result<Vec<std::ops::Range<usize>>> {
    let parts = crate::content::parts(content)?;
    if parts.len() % 2 != 1 {
        return Err(StoreError::stored(0, "a message's content has no fields"));
    }
    Ok(parts)
}

/// One event's content and value hash, prepared before its parsed payload is
/// released.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct PreparedEvent {
    /// The event's ID before any session or message remapping.
    pub(crate) content_id: String,
    /// The hash of its data, by which composition chooses between parses.
    #[serde(with = "bytes_as_text")]
    pub(crate) hash: [u8; 32],
    /// Its fields then its data.
    pub(crate) content: crate::content::PieceLocation,
    pub(crate) fields_length: u64,
}

impl PreparedEvent {
    pub(crate) fn new(
        event: &mut Event,
        stored: &[StoredField],
        packer: &mut crate::content::Packer,
    ) -> Result<Self> {
        // Identity and revision selection see the original data. The stored
        // body keeps its input key order and can contain stored-field markers.
        let canonical = canonical_json::canonical_json(&event.data).map_err(identity_encoding)?;
        let content_id =
            source_event_id(event).unwrap_or_else(|| hash_event_content(event, &canonical));
        let hash = *blake3::hash(&canonical).as_bytes();
        drop(canonical);

        let mut piece = event_fields(event)?;
        let fields_length = piece.len() as u64;
        if stored.is_empty() {
            serde_json::to_writer(&mut piece, &event.data)?;
        } else {
            let mut value = event.data.clone();
            for field in stored {
                crate::content::leave_stored(&mut value, field)?;
            }
            serde_json::to_writer(&mut piece, &value)?;
        }
        Ok(Self {
            content_id,
            hash,
            content: packer.add(&piece)?,
            fields_length,
        })
    }

    /// The length of its data, which follows its fields.
    pub(crate) fn data_length(&self) -> u64 {
        self.content.length - self.fields_length
    }
}

/// An event's fields as stored: the encoded Event without its data. The
/// event is given back as it was.
fn event_fields(event: &mut Event) -> Result<Vec<u8>> {
    let data = std::mem::take(&mut event.data);
    let fields = serde_json::to_vec(&*event);
    event.data = data;
    Ok(fields?)
}

/// The hash a value is chosen by between parses: of its canonical JSON.
pub(crate) fn value_hash(value: &impl serde::Serialize) -> Result<[u8; 32]> {
    let canonical = canonical_json::canonical_json(value).map_err(identity_encoding)?;
    Ok(*blake3::hash(&canonical).as_bytes())
}

/// A document's block rows, packed: each block's body, its text's hash and
/// its structured value.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct PackedBlocks {
    #[serde(with = "bytes_as_text")]
    pub(crate) hash: [u8; 32],
    pub(crate) blocks: Vec<Vec<u8>>,
    pub(crate) texts: Vec<Option<[u8; 32]>>,
    /// Each block's structured value, packed for `document_block.data`.
    pub(crate) data: Vec<Option<Vec<u8>>>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct PreparedDocument {
    pub(crate) id: DocumentId,
    #[serde(with = "bytes_as_text")]
    pub(crate) time: Vec<u8>,
    /// The document without its blocks, packed JSON.
    #[serde(with = "bytes_as_text")]
    pub(crate) fields: Vec<u8>,
    #[serde(with = "bytes_as_text")]
    pub(crate) body: Vec<u8>,
    content: PackedBlocks,
}

impl std::ops::Deref for PreparedDocument {
    type Target = PackedBlocks;
    fn deref(&self) -> &Self::Target {
        &self.content
    }
}

impl PreparedDocument {
    pub(crate) fn new(document: &Document) -> Result<Self> {
        RowPacker::new()?.pack_document(document)
    }
}

pub(crate) fn read_json<T: DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    let mut reader = serde_json::Deserializer::from_slice(bytes);
    reader.disable_recursion_limit();
    let value = T::deserialize(&mut reader)?;
    reader.end()?;
    Ok(value)
}

pub(crate) fn unpack_json<T: DeserializeOwned>(packed: &[u8]) -> Result<T> {
    read_json(&unpack_bytes(packed)?)
}

/// One independent frame per row; both encoders are reused for the batch.
pub(crate) struct RowPacker {
    plain: zstd::bulk::Compressor<'static>,
    rows: zstd::bulk::Compressor<'static>,
    empty_text_block: Option<Vec<u8>>,
}

impl RowPacker {
    pub(crate) fn new() -> std::io::Result<Self> {
        Ok(Self {
            plain: zstd::bulk::Compressor::new(LEVEL)?,
            rows: zstd::bulk::Compressor::with_prepared_dictionary(&ROW_ENCODER)?,
            empty_text_block: None,
        })
    }

    fn pack_row(&mut self, bytes: &[u8]) -> std::io::Result<Vec<u8>> {
        let plain = self.plain.compress(bytes)?;
        let dictionary = self.rows.compress(bytes)?;
        Ok(if dictionary.len() < plain.len() {
            dictionary
        } else {
            plain
        })
    }

    pub(crate) fn pack_json(&mut self, value: &impl Serialize) -> Result<Vec<u8>> {
        Ok(self.pack_row(&serde_json::to_vec(value)?)?)
    }

    pub(crate) fn pack_document(&mut self, document: &Document) -> Result<PreparedDocument> {
        let fields = Document {
            id: document.id.clone(),
            purpose: document.purpose,
            title: document.title.clone(),
            source_time: document.source_time,
            source_time_quality: document.source_time_quality,
            source_time_precision: document.source_time_precision,
            source_time_until: document.source_time_until,
            source_sequence: document.source_sequence,
            source_revision: document.source_revision,
            authorship: document.authorship,
            blocks: Vec::new(),
            metadata: document.metadata.clone(),
        };
        let hash = *canonical_json::canonical_hash("polylogue-document-v1", document)
            .map_err(identity_encoding)?
            .as_bytes();
        Ok(PreparedDocument {
            id: document.id.clone(),
            time: time_bytes(document.source_time, document.time_accuracy())?,
            body: self.pack_version(document, &document.blocks)?,
            fields: self.pack_json(&fields)?,
            content: self.pack_blocks(&document.blocks, hash)?,
        })
    }

    fn pack_version(&mut self, value: &impl Serialize, blocks: &[Block]) -> Result<Vec<u8>> {
        let mut value = serde_json::to_value(value)?;
        for (stored, block) in value["blocks"]
            .as_array_mut()
            .expect("blocks are an array")
            .iter_mut()
            .zip(blocks)
        {
            if block_text(block).is_some() {
                let field = match block {
                    Block::ToolResult { .. } => "output",
                    Block::ToolCall { .. } => "written_text",
                    // A summary standing alone is the block's text.
                    Block::Thinking { text: None, .. } => "summary",
                    _ => "text",
                };
                stored[field] = serde_json::Value::String(String::new());
            }
        }
        self.pack_json(&value)
    }

    fn pack_block_body(&mut self, block: &Block) -> Result<Vec<u8>> {
        if matches!(block, Block::Text { .. }) {
            // The content is stored in text groups. Every prose block has the
            // same packed body, regardless of its original text.
            if let Some(body) = &self.empty_text_block {
                return Ok(body.clone());
            }
            let body = self.pack_row(&block_bytes(block)?)?;
            self.empty_text_block = Some(body.clone());
            return Ok(body);
        }
        Ok(self.pack_row(&block_bytes(block)?)?)
    }

    fn pack_blocks(&mut self, blocks: &[Block], hash: [u8; 32]) -> Result<PackedBlocks> {
        let mut packed = Vec::with_capacity(blocks.len());
        let mut data = Vec::with_capacity(blocks.len());
        for block in blocks {
            packed.push(self.pack_block_body(block)?);
            data.push(
                block_data(block)
                    .map(|value| self.pack_json(value))
                    .transpose()?,
            );
        }
        Ok(PackedBlocks {
            hash,
            texts: text_hashes(blocks),
            blocks: packed,
            data,
        })
    }
}

fn block_bytes(block: &Block) -> Result<Vec<u8>> {
    let body = match block {
        Block::Text { .. } => Block::Text {
            text: String::new(),
        },
        Block::Thinking {
            text: Some(_),
            summary,
            signature,
            redacted,
        } => Block::Thinking {
            text: Some(String::new()),
            summary: summary.clone(),
            signature: signature.clone(),
            redacted: *redacted,
        },
        // A summary standing alone is the block's text.
        Block::Thinking {
            text: None,
            summary: Some(_),
            signature,
            redacted,
        } => Block::Thinking {
            text: None,
            summary: Some(String::new()),
            signature: signature.clone(),
            redacted: *redacted,
        },
        Block::ToolResult {
            reported_duration_ms,
            call_id,
            outcome,
            output,
            data,
            attachments,
            output_file,
        } if output.is_some() || data.is_some() => Block::ToolResult {
            reported_duration_ms: *reported_duration_ms,
            call_id: call_id.clone(),
            outcome: outcome.clone(),
            output: output.as_ref().map(|_| String::new()),
            data: None,
            attachments: attachments.clone(),
            output_file: output_file.clone(),
        },
        Block::ToolCall {
            written_text: Some(_),
            ..
        } => {
            let mut body = block.clone();
            if let Block::ToolCall { written_text, .. } = &mut body {
                *written_text = Some(String::new());
            }
            body
        }
        // These values are stored whole, so serialization can borrow them.
        _ => return Ok(serde_json::to_vec(block)?),
    };
    Ok(serde_json::to_vec(&body)?)
}

pub(crate) fn identity_encoding(error: canonical_json::Error) -> StoreError {
    StoreError::Invalid(error.to_string())
}

/// The ID used for an event without a separately supplied row ID.
pub(crate) fn event_content_id(event: &Event) -> Result<String> {
    if let Some(id) = source_event_id(event) {
        return Ok(id);
    }
    let canonical = canonical_json::canonical_json(&event.data).map_err(identity_encoding)?;
    Ok(hash_event_content(event, &canonical))
}

fn source_event_id(event: &Event) -> Option<String> {
    reading_id(event).or_else(|| hook_event_id(event))
}

/// Identical state recorded after different messages is distinct. Byte
/// ranges do not change the event's identity when another input supplies it.
fn hash_event_content(e: &Event, canonical: &[u8]) -> String {
    let mut h = blake3::Hasher::new();
    if let Some(session) = &e.session {
        h.update(session.to_string().as_bytes());
    } else {
        h.update(b"\0input-event-content-v1\0");
    }
    h.update(b"\0");
    h.update(e.kind.as_bytes());
    h.update(b"\0");
    h.update(
        &e.at
            .map(Timestamp::unix_ms)
            .unwrap_or(i64::MIN)
            .to_le_bytes(),
    );
    h.update(canonical);
    if let Some(after) = &e.after {
        h.update(b"\0after\0");
        h.update(after.to_string().as_bytes());
    }
    h.finalize().to_hex().to_string()
}

// Each domain's empty hasher derives its context key once per process.
static READING_ID: LazyLock<blake3::Hasher> =
    LazyLock::new(|| blake3::Hasher::new_derive_key("polylogue reading v1"));
static HOOK_EVENT_ID: LazyLock<blake3::Hasher> =
    LazyLock::new(|| blake3::Hasher::new_derive_key("polylogue hook event v1"));

/// A usage or quota reading names its own identity, which every copy of
/// it shares: it is stored once per origin under that identity.
fn reading_id(e: &Event) -> Option<String> {
    use polylogue_model::reports::{QUOTA_REPORT, USAGE_REPORT};
    if e.kind != USAGE_REPORT && e.kind != QUOTA_REPORT {
        return None;
    }
    let report = e.data.get("report_id")?.as_str()?;
    let origin = e.session.as_ref()?.origin();
    Some(hash_source_event(
        &READING_ID,
        &[e.kind.as_str(), origin.as_str(), report],
    ))
}

/// A hook event that carries its own `event_id` is named by its session and
/// that ID, so copies of one hook invocation whose bytes differ (saved by two
/// spools, or re-serialized) are one event. Only the hook reader's routed
/// kinds carry one.
fn hook_event_id(e: &Event) -> Option<String> {
    if !["hook_", "process_", "registry_", "git_"]
        .iter()
        .any(|prefix| e.kind.starts_with(prefix))
    {
        return None;
    }
    let event = e
        .data
        .get("event_id")?
        .as_str()
        .filter(|id| !id.is_empty())?;
    let session = e.session.as_ref()?.to_string();
    Some(hash_source_event(
        &HOOK_EVENT_ID,
        &[session.as_str(), event],
    ))
}

fn hash_source_event(hasher: &blake3::Hasher, parts: &[&str]) -> String {
    let mut h = hasher.clone();
    for part in parts {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part.as_bytes());
    }
    h.finalize().to_hex().to_string()
}

/// Reads a block back from a packed `document_block.body`.
pub(crate) fn unpack_block(packed: &[u8]) -> Result<Block> {
    unpack_json(packed)
}

/// The text a block keeps in the `text` table rather than its packed body.
pub(crate) fn block_text(block: &Block) -> Option<&str> {
    match block {
        Block::Text { text } if !text.is_empty() => Some(text),
        Block::Thinking { text: Some(t), .. } if !t.is_empty() => Some(t),
        Block::Thinking {
            text: None,
            summary: Some(t),
            ..
        } if !t.is_empty() => Some(t),
        Block::ToolCall {
            written_text: Some(t),
            ..
        } if !t.is_empty() => Some(t),
        Block::ToolResult {
            output: Some(o), ..
        } if !o.is_empty() => Some(o),
        _ => None,
    }
}

/// The structured value a block keeps apart from its body: a tool result's
/// data. No text view shows it, and it can be most of a large message, so a
/// text read never decodes it.
pub(crate) fn block_data(block: &Block) -> Option<&serde_json::Value> {
    match block {
        Block::ToolResult {
            data: Some(data), ..
        } => Some(data),
        _ => None,
    }
}

/// Puts a block's structured value back.
pub(crate) fn set_data(block: &mut Block, value: serde_json::Value) {
    if let Block::ToolResult { data, .. } = block {
        *data = Some(value);
    }
}

/// Puts a block's text back from its `text` row.
pub(crate) fn restore_text(block: &mut Block, text: String) {
    match block {
        Block::Text { text: t } => *t = text,
        Block::Thinking {
            text: None,
            summary: summary @ Some(_),
            ..
        } => *summary = Some(text),
        Block::Thinking { text: t, .. } => *t = Some(text),
        Block::ToolResult { output, .. } => *output = Some(text),
        Block::ToolCall { written_text, .. } => *written_text = Some(text),
        _ => {}
    }
}

/// A message's place in its session (docs/sessions.md, messages), as
/// [`ORDER_LENGTH`] bytes that compare as (order time, input, sequence,
/// record position): `00` and eight zero bytes for an unknown order time, or
/// `01` and the time; then the first sixteen bytes of the BLAKE3 hash of the
/// input's ID, which orders inputs by their content and never by arrival;
/// then the sequence and the record position. Each number is eight
/// big-endian bytes of its value with the sign bit flipped. Every order has
/// the same length, so a key may follow it directly.
pub(crate) fn message_order_key(
    order_time: Option<i64>,
    input: &str,
    seq: i64,
    position: i64,
) -> Vec<u8> {
    let sortable = |n: i64| ((n as u64) ^ (1 << 63)).to_be_bytes();
    let mut bytes = Vec::with_capacity(ORDER_LENGTH);
    match order_time {
        None => bytes.extend_from_slice(&[0; 9]),
        Some(ms) => {
            bytes.push(1);
            bytes.extend_from_slice(&sortable(ms));
        }
    }
    bytes.extend_from_slice(&blake3::hash(input.as_bytes()).as_bytes()[..16]);
    bytes.extend_from_slice(&sortable(seq));
    bytes.extend_from_slice(&sortable(position));
    bytes
}

/// The place of an event that states no time and follows no message: after
/// every placed row of its session (`02`, then [`message_order_key`]'s
/// fields), so a new or restated one reaches only the session's tail
/// (docs/sessions.md, events). Unlike a message without a time, which comes
/// at the start in its input's order, such an event has no place in the
/// conversation to keep.
pub(crate) fn unplaced_event_order_key(input: &str, seq: i64, position: i64) -> Vec<u8> {
    let mut bytes = message_order_key(None, input, seq, position);
    bytes[0] = 2;
    bytes
}

/// Whether a session order is an unplaced event's
/// ([`unplaced_event_order_key`]): after every placed row.
pub(crate) fn is_unplaced(order: &[u8]) -> bool {
    order.first() == Some(&2)
}

/// The order time a session order was made with ([`message_order_key`]).
pub(crate) fn order_time_of(order: &[u8]) -> Option<i64> {
    let time: [u8; 8] = order.get(1..9)?.try_into().ok()?;
    (order.first() == Some(&1)).then(|| (u64::from_be_bytes(time) ^ (1 << 63)) as i64)
}

/// The length of every session order.
pub(crate) const ORDER_LENGTH: usize = 1 + 8 + 16 + 8 + 8;

#[cfg(test)]
mod tests;

pub(crate) fn source_version(hash: &[u8]) -> Result<polylogue_model::BlobHash> {
    Ok(polylogue_model::BlobHash(hash.try_into().map_err(
        |error| {
            crate::StoreError::stored_data(format!(
                "a message source version is not a BLAKE3 hash ({} bytes): {error}",
                hash.len()
            ))
        },
    )?))
}

pub(crate) fn source_ordinal(value: &str) -> Result<u64> {
    value
        .parse()
        .ok()
        .filter(|n: &u64| n.to_string() == value)
        .ok_or_else(|| {
            crate::StoreError::stored_data(format!("invalid source block number {value:?}"))
        })
}
