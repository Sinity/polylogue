//! Content stored once in the index (docs/archive.md, content). Texts,
//! message parses and event parses keep their bytes in groups: each
//! `content_group` row is one zstd frame of about `GROUP_BYTES` of pieces
//! laid one after another in the order they were written, and a row names
//! its piece by group, start and length in the group's decoded bytes. The
//! session rows name the piece of the parse they show; nothing is copied.
//! Groups are made off the writer (the parse workers compress them) and
//! never change once stored, and a group's key is never given to another
//! group, so a reference read once stays valid while the group exists.
use crate::keys_by_hash::KeysByHash;
use crate::row::Rows as _;
use crate::{Result, StoreError};
use rusqlite::{Connection, OptionalExtension as _};
use std::cell::RefCell;
use std::ops::Range;
use std::sync::Arc;

/// Uncompressed bytes a group collects before it is closed. A piece longer
/// than this is a group of its own.
pub(crate) const GROUP_BYTES: usize = 64 * 1024;
/// Workers compress; the writer and readers only copy and decode.
const LEVEL: i32 = 3;
/// The decoded group a thread last read is kept for the next read when it is
/// no larger than this, so a group holding one very large piece is not held.
const KEPT_GROUP_BYTES: usize = 4 * GROUP_BYTES;

/// One compressed group and the hash that names it: two equal groups are one
/// row. A group compressed in this process also holds its decoded bytes,
/// which the writer hands to [`DECODED`] when it stores the group, so the
/// transaction's composition and the summaries that follow it read them
/// without decoding; a group read back from a staged file has none.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct Group {
    pub(crate) hash: [u8; 32],
    pub(crate) body: Vec<u8>,
    #[serde(skip)]
    decoded: Option<Arc<[u8]>>,
}

impl PartialEq for Group {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.body == other.body
    }
}

impl Group {
    fn compress(bytes: &[u8]) -> Result<Self> {
        let body = COMPRESSOR.with(|compressor| {
            let mut compressor = compressor.borrow_mut();
            let compressor = match &mut *compressor {
                Some(compressor) => compressor,
                empty => empty.insert(zstd::bulk::Compressor::new(LEVEL)?),
            };
            compressor.compress(bytes)
        })?;
        Ok(Self {
            hash: *blake3::hash(&body).as_bytes(),
            body,
            decoded: Some(Arc::from(bytes)),
        })
    }

    /// Makes the group's decoded bytes readable from [`DECODED`].
    fn hand_on(&self) {
        if let Some(decoded) = &self.decoded {
            DECODED.remember(self.hash, Arc::clone(decoded));
        }
    }
}

/// Decoded bytes the cache of recently stored and read groups holds at
/// most: about two index batches of content (a batch is 64 MiB of source),
/// so the summaries that follow a commit find what it wrote.
const DECODED_CACHE_BYTES: usize = 128 * 1024 * 1024;

/// Decoded group bytes by the hash of the compressed group. Equal compressed
/// bytes decode to equal bytes, so an entry is right for every archive,
/// connection and snapshot; entries leave oldest first.
static DECODED: DecodedGroups = DecodedGroups(std::sync::Mutex::new(DecodedInner {
    groups: None,
    order: std::collections::VecDeque::new(),
    bytes: 0,
}));

struct DecodedGroups(std::sync::Mutex<DecodedInner>);

struct DecodedInner {
    groups: Option<std::collections::HashMap<[u8; 32], Arc<[u8]>>>,
    order: std::collections::VecDeque<[u8; 32]>,
    bytes: usize,
}

impl DecodedGroups {
    fn get(&self, hash: &[u8; 32]) -> Option<Arc<[u8]>> {
        let inner = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.groups.as_ref()?.get(hash).cloned()
    }

    fn remember(&self, hash: [u8; 32], decoded: Arc<[u8]>) {
        if decoded.len() > KEPT_GROUP_BYTES {
            return;
        }
        let mut inner = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let inner = &mut *inner;
        let groups = inner.groups.get_or_insert_with(Default::default);
        if groups.contains_key(&hash) {
            return;
        }
        inner.bytes += decoded.len();
        groups.insert(hash, decoded);
        inner.order.push_back(hash);
        while inner.bytes > DECODED_CACHE_BYTES {
            let Some(oldest) = inner.order.pop_front() else {
                break;
            };
            if let Some(left) = groups.remove(&oldest) {
                inner.bytes -= left.len();
            }
        }
    }
}

/// The decoded bytes of the group whose compressed bytes are `body`, from
/// the cache or decoded and kept there.
fn decoded_group(hash: [u8; 32], body: impl FnOnce() -> Result<Vec<u8>>) -> Result<Arc<[u8]>> {
    if let Some(decoded) = DECODED.get(&hash) {
        return Ok(decoded);
    }
    let decoded: Arc<[u8]> = Arc::from(decode(&body()?)?);
    DECODED.remember(hash, Arc::clone(&decoded));
    Ok(decoded)
}

/// Where a piece lies in the groups prepared with it: the group's place in
/// that list, and the piece's start and length in its decoded bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct PieceLocation {
    pub(crate) group: usize,
    pub(crate) start: u64,
    pub(crate) length: u64,
}

/// Groups prepared together (one parse step's), in the order they were made.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Groups(Vec<Group>);

impl From<Vec<Group>> for Groups {
    fn from(groups: Vec<Group>) -> Self {
        Self(groups)
    }
}

impl From<Groups> for Vec<Group> {
    fn from(groups: Groups) -> Self {
        groups.0
    }
}

impl Groups {
    pub(crate) fn get(&self, group: usize) -> Result<&Group> {
        self.0
            .get(group)
            .ok_or_else(|| StoreError::internal("a prepared piece names no group"))
    }

    /// The bytes of a prepared piece.
    pub(crate) fn read(&self, placed: PieceLocation) -> Result<Vec<u8>> {
        let group = self.get(placed.group)?;
        slice(&group.body, to_i64(placed.start)?, to_i64(placed.length)?)
    }
}

fn to_i64(n: u64) -> Result<i64> {
    i64::try_from(n).map_err(|_| StoreError::internal("a piece lies beyond SQLite's range"))
}

/// Lays pieces one after another into groups of about [`GROUP_BYTES`].
#[derive(Default)]
pub(crate) struct Packer {
    groups: Vec<Group>,
    pending: Vec<u8>,
    /// Pieces in `pending`, counted apart from its bytes: an empty piece
    /// still needs its group.
    members: usize,
}

impl Packer {
    /// A packer whose groups follow `groups`.
    pub(crate) fn continuing(groups: Groups) -> Self {
        Self {
            groups: groups.0,
            pending: Vec::new(),
            members: 0,
        }
    }

    /// Adds a piece; where it will lie once the groups are finished.
    pub(crate) fn add(&mut self, piece: &[u8]) -> Result<PieceLocation> {
        if self.members > 0 && self.pending.len() + piece.len() > GROUP_BYTES {
            self.close()?;
        }
        let placed = PieceLocation {
            group: self.groups.len(),
            start: self.pending.len() as u64,
            length: piece.len() as u64,
        };
        self.pending.extend_from_slice(piece);
        self.members += 1;
        Ok(placed)
    }

    fn close(&mut self) -> Result<()> {
        self.groups.push(Group::compress(&self.pending)?);
        self.pending.clear();
        self.members = 0;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<Groups> {
        if self.members > 0 {
            self.close()?;
        }
        Ok(Groups(self.groups))
    }
}

/// The row of a group, stored once: a group already stored with the same
/// bytes is shared. The writer's keys answer for groups it knows; a group
/// stored by another connection (test archives) is found by the unique
/// index on its hash.
pub(crate) fn store(conn: &Connection, keys: &mut KeysByHash, group: &Group) -> Result<i64> {
    group.hand_on();
    if let Some(id) = keys.group(&group.hash) {
        return Ok(id);
    }
    let inserted: Option<i64> = conn.value(
        "INSERT INTO content_group(hash,body) VALUES (?1,?2) ON CONFLICT(hash) DO NOTHING RETURNING id",
        rusqlite::params![group.hash.as_slice(), group.body],
    )?;
    let id = match inserted {
        Some(id) => id,
        None => conn
            .value(
                "SELECT id FROM content_group WHERE hash=?1",
                [group.hash.as_slice()],
            )?
            .ok_or_else(|| StoreError::internal("a group's insert conflicted with no row"))?,
    };
    keys.group_added(group.hash, id);
    Ok(id)
}

/// The rows of one list of prepared groups, each stored when a row first
/// names it.
pub(crate) struct StoredGroupRows<'g> {
    groups: &'g Groups,
    rows: Vec<Option<i64>>,
}

impl<'g> StoredGroupRows<'g> {
    pub(crate) fn new(groups: &'g Groups) -> Self {
        Self {
            groups,
            rows: vec![None; groups.0.len()],
        }
    }

    /// The stored row of a prepared piece's group, and where the piece lies.
    pub(crate) fn place(
        &mut self,
        conn: &Connection,
        keys: &mut KeysByHash,
        placed: PieceLocation,
    ) -> Result<ContentRange> {
        let group = self.groups.get(placed.group)?;
        let row = match self.rows[placed.group] {
            Some(row) => row,
            None => {
                let row = store(conn, keys, group)?;
                self.rows[placed.group] = Some(row);
                row
            }
        };
        Ok(ContentRange {
            group: row,
            start: to_i64(placed.start)?,
            length: to_i64(placed.length)?,
        })
    }
}

/// The provider fields of message `message_pk`: from the header of its main
/// parse's piece (`encoding::message_content`, the message without its
/// blocks), which the content field group always comes from. A message
/// written without a parse (test archives) has none.
pub(crate) fn message_attrs(
    conn: &Connection,
    reader: &mut Reader,
    message_pk: impl rusqlite::ToSql,
) -> Result<serde_json::Map<String, serde_json::Value>> {
    let range: Option<ContentRange> = conn
        .prepare_cached(
            "SELECT r.content_group, r.content_start, r.content_length
             FROM message m JOIN message_parse r
             ON r.input_pk=m.input_pk AND r.chain=m.source_chain AND r.source_start=m.source_start
                AND r.hash=m.version_hash
             WHERE m.pk=?1 ORDER BY r.message_id=m.id DESC LIMIT 1",
        )?
        .query_row([message_pk], |row| {
            Ok(ContentRange {
                group: row.get(0)?,
                start: row.get(1)?,
                length: row.get(2)?,
            })
        })
        .optional()?;
    let Some(range) = range else {
        return Ok(serde_json::Map::new());
    };
    let piece = reader.bytes(conn, range)?;
    let header = parts(piece)?
        .into_iter()
        .next()
        .ok_or_else(|| StoreError::stored(0, "a message piece has no header"))?;
    let message: polylogue_model::Message = serde_json::from_slice(&piece[header])
        .map_err(|_| StoreError::stored(0, "a message piece's header is unreadable"))?;
    Ok(message.attrs)
}

/// A stored piece: its group's row, start and length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ContentRange {
    pub(crate) group: i64,
    pub(crate) start: i64,
    pub(crate) length: i64,
}

/// A stored piece that may be followed by a second one, its data: a block's
/// body and its structured value, or an event's fields and its data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ContentPiece {
    pub(crate) group: i64,
    pub(crate) start: i64,
    pub(crate) length: i64,
    pub(crate) data_length: Option<i64>,
}

impl ContentPiece {
    /// The piece in columns `at..at + 4` of `row`: group, start, length and
    /// data length.
    pub(crate) fn of(row: &rusqlite::Row<'_>, at: usize) -> rusqlite::Result<Self> {
        Ok(Self {
            group: row.get(at)?,
            start: row.get(at + 1)?,
            length: row.get(at + 2)?,
            data_length: row.get(at + 3)?,
        })
    }

    /// Where its data lies, when it has data.
    pub(crate) fn data(&self) -> Option<ContentRange> {
        self.data_length.map(|length| ContentRange {
            group: self.group,
            start: self.start + self.length,
            length,
        })
    }

    pub(crate) fn body(&self) -> ContentRange {
        ContentRange {
            group: self.group,
            start: self.start,
            length: self.length,
        }
    }
}

/// SQL for the JSON text of the body of the block or event row `{r}`: a
/// block with its text moved out, or an event's fields.
pub(crate) const BODY_SQL: &str =
    "(SELECT pl_text_at({r}_g.body,{r}.content_start,{r}.content_length)
 FROM content_group {r}_g WHERE {r}_g.id={r}.content_group)";
/// SQL for the JSON text of the data of the block or event row `{r}`: a
/// tool result's structured value or an event's data; NULL when it has none.
pub(crate) const DATA_SQL: &str =
    "(SELECT pl_text_at({r}_g.body,{r}.content_start+{r}.content_length,{r}.data_length)
 FROM content_group {r}_g WHERE {r}_g.id={r}.content_group AND {r}.data_length IS NOT NULL)";
/// [`BODY_SQL`] as bytes.
pub(crate) const BODY_BYTES_SQL: &str =
    "(SELECT pl_content({r}_g.body,{r}.content_start,{r}.content_length)
 FROM content_group {r}_g WHERE {r}_g.id={r}.content_group)";
/// [`DATA_SQL`] as bytes.
pub(crate) const DATA_BYTES_SQL: &str =
    "(SELECT pl_content({r}_g.body,{r}.content_start+{r}.content_length,{r}.data_length)
 FROM content_group {r}_g WHERE {r}_g.id={r}.content_group AND {r}.data_length IS NOT NULL)";

/// One of the SQL expressions above for the row named `row`.
pub(crate) fn sql_for(expression: &str, row: &str) -> String {
    expression.replace("{r}", row)
}

/// Removes a group once no text, message parse or event parse names it.
/// The session rows name only pieces of the parses present, so a group no
/// reading names is named by nothing.
pub(crate) fn release(conn: &Connection, keys: &mut KeysByHash, group: i64) -> Result<()> {
    let removed: Option<[u8; 32]> = conn.value(
        "DELETE FROM content_group WHERE id=?1
         AND NOT EXISTS(SELECT 1 FROM text WHERE group_id=?1)
         AND NOT EXISTS(SELECT 1 FROM message_parse WHERE content_group=?1)
         AND NOT EXISTS(SELECT 1 FROM event_parse WHERE content_group=?1)
         RETURNING hash",
        [group],
    )?;
    if let Some(hash) = removed {
        keys.group_removed(&hash);
    }
    Ok(())
}

/// Stores a piece in a group of its own, for rows written without a parse
/// (test archives).
#[cfg(test)]
pub(crate) fn store_piece(
    conn: &Connection,
    body: &[u8],
    data: Option<&[u8]>,
) -> Result<ContentPiece> {
    let mut bytes = body.to_vec();
    bytes.extend_from_slice(data.unwrap_or_default());
    // Test archives write beside the writer; the unique index finds a
    // group already stored.
    let group = store(conn, &mut KeysByHash::default(), &Group::compress(&bytes)?)?;
    Ok(ContentPiece {
        group,
        start: 0,
        length: body.len() as i64,
        data_length: data.map(|data| data.len() as i64),
    })
}

/// Points row `pk` of `table` (`block` or `event`) at a new piece holding
/// `body` (else the row's own body) and `data`, as a parse holding them
/// would have (test archives).
#[cfg(test)]
pub(crate) fn rewrite_piece(
    conn: &Connection,
    table: &str,
    pk: i64,
    body: Option<&[u8]>,
    data: Option<&[u8]>,
) -> Result<()> {
    let stored = conn.query_row(
        &format!(
            "SELECT content_group,content_start,content_length,data_length FROM {table} WHERE pk=?1"
        ),
        [pk],
        |r| ContentPiece::of(r, 0),
    )?;
    let own = Reader::default().bytes(conn, stored.body())?.to_vec();
    let piece = store_piece(conn, body.unwrap_or(&own), data)?;
    conn.execute(
        &format!(
            "UPDATE {table} SET content_group=?2,content_start=?3,content_length=?4,data_length=?5 WHERE pk=?1"
        ),
        rusqlite::params![pk, piece.group, piece.start, piece.length, piece.data_length],
    )?;
    Ok(())
}

/// Points the rows of `table` (`block` or `event`) matching `condition` at a
/// piece whose body does not decode, keeping their data's length (test
/// archives: what a reader never decodes cannot fail it).
#[cfg(test)]
pub(crate) fn poison_bodies(
    conn: &Connection,
    table: &str,
    condition: &str,
    params: impl rusqlite::Params,
) -> Result<usize> {
    let rows = matching(conn, table, condition, params)?;
    for &pk in &rows {
        let stored = conn.query_row(
            &format!("SELECT content_group,content_start,content_length,data_length FROM {table} WHERE pk=?1"),
            [pk],
            |r| ContentPiece::of(r, 0),
        )?;
        let data = match stored.data() {
            Some(data) => Some(Reader::default().bytes(conn, data)?.to_vec()),
            None => None,
        };
        rewrite_piece(conn, table, pk, Some(b"\xff"), data.as_deref())?;
    }
    Ok(rows.len())
}

/// Points the rows of `table` matching `condition` at a piece whose data does
/// not decode, keeping their body (test archives).
#[cfg(test)]
pub(crate) fn poison_data(
    conn: &Connection,
    table: &str,
    condition: &str,
    params: impl rusqlite::Params,
) -> Result<usize> {
    let rows = matching(conn, table, condition, params)?;
    for &pk in &rows {
        rewrite_piece(conn, table, pk, None, Some(b"\xff"))?;
    }
    Ok(rows.len())
}

#[cfg(test)]
fn matching(
    conn: &Connection,
    table: &str,
    condition: &str,
    params: impl rusqlite::Params,
) -> Result<Vec<i64>> {
    conn.values(&format!("SELECT pk FROM {table} WHERE {condition}"), params)
}

/// Reads stored pieces by their group's key on one connection, decoding a
/// group once for consecutive pieces of it. Groups never change and keys are
/// never reused, so the decoded group stays right across transactions.
#[derive(Default)]
pub(crate) struct Reader {
    last: Option<(i64, Arc<[u8]>)>,
}

impl Reader {
    pub(crate) fn bytes(&mut self, conn: &Connection, stretch: ContentRange) -> Result<&[u8]> {
        if self
            .last
            .as_ref()
            .is_none_or(|(id, _)| *id != stretch.group)
        {
            let hash: [u8; 32] = conn
                .value(
                    "SELECT hash FROM content_group WHERE id=?1",
                    [stretch.group],
                )?
                .ok_or_else(|| StoreError::stored(0, "a stored piece names no group"))?;
            let decoded = decoded_group(hash, || {
                conn.value(
                    "SELECT body FROM content_group WHERE id=?1",
                    [stretch.group],
                )?
                .ok_or_else(|| StoreError::stored(0, "a stored piece names no group"))
            })?;
            self.last = Some((stretch.group, decoded));
        }
        let decoded = &self.last.as_ref().expect("just read").1;
        decoded
            .get(range(stretch.start, stretch.length)?)
            .ok_or_else(|| StoreError::stored(0, "a stored piece lies outside its group"))
    }

    /// A stored piece read as JSON.
    pub(crate) fn json<T: serde::de::DeserializeOwned>(
        &mut self,
        conn: &Connection,
        stretch: ContentRange,
    ) -> Result<T> {
        crate::encoding::read_json(self.bytes(conn, stretch)?)
    }
}

/// A group's compressed bytes and, once decoded, its decoded bytes.
type KeptGroup = (Vec<u8>, Option<Arc<[u8]>>);

thread_local! {
    /// Each worker reuses its compression context: creating one per group
    /// costs more than compressing a small group.
    static COMPRESSOR: RefCell<Option<zstd::bulk::Compressor<'static>>> = const { RefCell::new(None) };
    /// The compressed and decoded bytes of the group this thread last read
    /// by its body. Groups are compared by their bytes, so the entry is right
    /// for any connection and any snapshot.
    static LAST_GROUP: RefCell<KeptGroup> = const { RefCell::new((Vec::new(), None)) };
}

/// The bytes at `start..start + length` of the group `body`. Consecutive
/// reads from one group decode it once.
pub(crate) fn slice(body: &[u8], start: i64, length: i64) -> Result<Vec<u8>> {
    let range = range(start, length)?;
    LAST_GROUP.with(|last| {
        let mut last = last.borrow_mut();
        if last.0 != body || last.1.is_none() {
            let decoded = decoded_group(*blake3::hash(body).as_bytes(), || Ok(body.to_vec()))?;
            if decoded.len() > KEPT_GROUP_BYTES {
                return within(&decoded, range).map(<[u8]>::to_vec);
            }
            *last = (body.to_vec(), Some(decoded));
        }
        within(last.1.as_deref().unwrap_or_default(), range).map(<[u8]>::to_vec)
    })
}

/// The text at `start..start + length` of the group `body`.
pub(crate) fn text(body: &[u8], start: i64, length: i64) -> Result<String> {
    String::from_utf8(slice(body, start, length)?)
        .map_err(|_| StoreError::stored(0, "a stored text is not valid UTF-8"))
}

pub(crate) fn decode(body: &[u8]) -> Result<Vec<u8>> {
    crate::writer::content_decoded();
    crate::encoding::unpack_bytes(body)
        .map_err(|error| StoreError::stored(0, format!("a content group does not decode: {error}")))
}

pub(crate) fn range(start: i64, length: i64) -> Result<Range<usize>> {
    usize::try_from(start)
        .ok()
        .zip(usize::try_from(length).ok())
        .and_then(|(start, length)| Some(start..start.checked_add(length)?))
        .ok_or_else(|| StoreError::stored(0, "a stored piece has an invalid place"))
}

fn within(group: &[u8], range: Range<usize>) -> Result<&[u8]> {
    group
        .get(range)
        .ok_or_else(|| StoreError::stored(0, "a stored piece lies outside its group"))
}

/// What a value left in the stored bytes reads as in the index
/// (docs/archive.md, content): a string naming the record that holds it, as
/// a byte range of the parse's chain, and the value's JSON pointer in that
/// record. Only a reader showing the value reads the record
/// ([`crate::read::Reader::resolve_stored_value`]).
pub(crate) fn stored_marker(field: &polylogue_model::StoredField) -> String {
    format!("{STORED}{} {} {}", field.start, field.end, field.pointer)
}

const STORED: &str = "\u{0}stored ";

/// Where a value [`stored_marker`] names is: the record's byte range in the
/// chain and the value's pointer in it.
pub(crate) fn stored_at(text: &str) -> Option<(u64, u64, &str)> {
    let rest = text.strip_prefix(STORED)?;
    let (start, rest) = rest.split_once(' ')?;
    let (end, pointer) = rest.split_once(' ')?;
    Some((start.parse().ok()?, end.parse().ok()?, pointer))
}

/// Replaces the value at `field.field` in `value` with its marker.
pub(crate) fn leave_stored(
    value: &mut serde_json::Value,
    field: &polylogue_model::StoredField,
) -> Result<()> {
    let slot = value.pointer_mut(&field.field).ok_or_else(|| {
        StoreError::internal(format!("a stored field names no value at {}", field.field))
    })?;
    *slot = serde_json::Value::String(stored_marker(field));
    Ok(())
}

/// Parts laid out as one piece: the part count and each part's length as
/// varints, then the parts one after another.
pub(crate) fn join_parts(parts: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.len() + 3).sum::<usize>() + 3);
    crate::row::put_varint(parts.len() as u64, &mut out);
    for part in parts {
        crate::row::put_varint(part.len() as u64, &mut out);
    }
    for part in parts {
        out.extend_from_slice(part);
    }
    out
}

/// Where each part of a piece made by [`join_parts`] lies in it.
pub(crate) fn parts(piece: &[u8]) -> Result<Vec<Range<usize>>> {
    let bad = || StoreError::stored(0, "a stored piece's parts are malformed");
    let mut rest = piece;
    let mut varint = || -> Result<usize> {
        crate::row::take_varint(&mut rest)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(bad)
    };
    let count = varint()?;
    let lengths = (0..count).map(|_| varint()).collect::<Result<Vec<_>>>()?;
    let mut at = piece.len() - rest.len();
    let mut ranges = Vec::with_capacity(count);
    for length in lengths {
        let end = at.checked_add(length).ok_or_else(bad)?;
        ranges.push(at..end);
        at = end;
    }
    if at != piece.len() {
        return Err(bad());
    }
    Ok(ranges)
}

#[cfg(test)]
mod tests;
