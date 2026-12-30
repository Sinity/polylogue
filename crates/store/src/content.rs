//! Content stored once in the index (docs/archive.md, content). Texts,
//! message parses and event parses keep their bytes in groups: each
//! `content_group` is one zstd frame of about `GROUP_BYTES` of pieces
//! laid one after another in the order they were written, and a row names
//! its piece by group, start and length in the group's decoded bytes. The
//! session rows name the piece of the parse they show; nothing is copied.
//! Groups are made off the writer (the parse workers compress them) and
//! never change once stored, and a group's key is never given to another
//! group, so a reference read once stays valid while the group exists.
//!
//! A group's bytes are appended to the index's content file
//! ([`file_path`]), and its `content_group` row says where: they are
//! written to the disk once, where a row in the index would go through the
//! index's log and be copied into it. The file is synced before any commit
//! that names bytes in it ([`sync_appended`]), so a committed row's bytes
//! are there; bytes after the last committed row's (a failed or lost
//! transaction's) are named by nothing. SQL reads a group's bytes as
//! `pl_group_body(body, at, length)` ([`register_group_body`]). A removed
//! group's bytes stay in the file until the index is built again.
use crate::row::Rows as _;
use crate::{Result, StoreError};
use rusqlite::Connection;
use std::cell::RefCell;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Uncompressed bytes a group collects before it is closed. A piece longer
/// than this is a group of its own.
pub(crate) const GROUP_BYTES: usize = 64 * 1024;
/// Workers compress; the writer and readers only copy and decode.
const LEVEL: i32 = 3;
/// The decoded group a thread last read is kept for the next read when it is
/// no larger than this, so a group holding one very large piece is not held.
const KEPT_GROUP_BYTES: usize = 4 * GROUP_BYTES;

/// Decoded groups kept by one physical index, within the capacity the
/// daemon's resident set gives them ([`crate::resident`]); none until it
/// does. Group keys are never reused within those files, including after a
/// source is retracted.
pub(crate) struct ResidentGroups {
    cache: quick_cache::sync::Cache<i64, Arc<Vec<u8>>, GroupWeight>,
    hits: AtomicU64,
    misses: AtomicU64,
}

#[derive(Clone)]
struct GroupWeight;

impl quick_cache::Weighter<i64, Arc<Vec<u8>>> for GroupWeight {
    fn weight(&self, _: &i64, bytes: &Arc<Vec<u8>>) -> u64 {
        bytes.capacity() as u64 + 64
    }
}

impl Default for ResidentGroups {
    fn default() -> Self {
        Self {
            cache: quick_cache::sync::Cache::with_weighter(4096, 0, GroupWeight),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }
}

impl ResidentGroups {
    pub(crate) fn prepare(&self, conn: &Connection, group: i64) -> Result<()> {
        if self.cache.capacity() > 0 && !self.cache.contains_key(&group) {
            let body: Option<Vec<u8>> = conn.value(
                "SELECT pl_group_body(body,at,length) FROM content_group WHERE id=?1 AND length<=?2",
                [group, KEPT_GROUP_BYTES as i64],
            )?;
            if let Some(body) = body
                && let Ok(Some(length)) = zstd::zstd_safe::get_frame_content_size(&body)
                && length <= KEPT_GROUP_BYTES as u64
            {
                self.cache.insert(group, Arc::new(decode(&body)?));
            }
        }
        Ok(())
    }

    /// Evicts down to `bytes` at once when it is lower than what is held.
    pub(crate) fn set_capacity(&self, bytes: u64) {
        if self.cache.capacity() != bytes {
            self.cache.set_capacity(bytes);
        }
    }

    /// Groups held and their bytes.
    pub(crate) fn size(&self) -> (u64, u64) {
        (self.cache.len() as u64, self.cache.weight())
    }

    /// Lookups that found their group, and those that did not.
    pub(crate) fn counts(&self) -> (u64, u64) {
        (self.hits.load(Relaxed), self.misses.load(Relaxed))
    }

    fn get(&self, group: i64) -> Option<Arc<Vec<u8>>> {
        if self.cache.capacity() == 0 {
            return None;
        }
        let found = self.cache.try_get(&group).ok().flatten();
        match found {
            Some(_) => self.hits.fetch_add(1, Relaxed),
            None => self.misses.fetch_add(1, Relaxed),
        };
        found
    }
}

/// One compressed group and the hash that names it: two equal groups are one
/// row.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Group {
    pub(crate) hash: [u8; 32],
    pub(crate) body: Vec<u8>,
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
        })
    }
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
#[derive(Debug, Clone, Default, PartialEq)]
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
    pub(crate) fn as_slice(&self) -> &[Group] {
        &self.0
    }

    pub(crate) fn get(&self, group: usize) -> Result<&Group> {
        self.0
            .get(group)
            .ok_or_else(|| StoreError::internal("a prepared piece names no group"))
    }

    /// Compare a run of prepared pieces without decoding their group for
    /// each row. Group numbers have meaning only within this part.
    pub(crate) fn reader(&self) -> PreparedPieces<'_> {
        PreparedPieces {
            groups: self,
            decoded: None,
        }
    }

    /// The bytes of a prepared piece.
    pub(crate) fn read(&self, placed: PieceLocation) -> Result<Vec<u8>> {
        self.with_piece(placed, |piece| Ok(piece.to_vec()))
    }

    /// Inspect a prepared piece while its group is decoded. The callback
    /// must use the given bytes without reading another content group.
    pub(crate) fn with_piece<T>(
        &self,
        placed: PieceLocation,
        read: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        let group = self.get(placed.group)?;
        with_slice(
            &group.body,
            to_i64(placed.start)?,
            to_i64(placed.length)?,
            read,
        )
    }
}

pub(crate) struct PreparedPieces<'a> {
    groups: &'a Groups,
    decoded: Option<(usize, Vec<u8>)>,
}

impl PreparedPieces<'_> {
    pub(crate) fn bytes(&mut self, place: PieceLocation) -> Result<&[u8]> {
        if self
            .decoded
            .as_ref()
            .is_none_or(|(index, _)| *index != place.group)
        {
            let body = &self.groups.get(place.group)?.body;
            self.decoded = Some((place.group, decode(body)?));
        }
        let (_, bytes) = self.decoded.as_ref().expect("group decoded above");
        within(bytes, range(to_i64(place.start)?, to_i64(place.length)?)?)
    }
}

fn to_i64(n: u64) -> Result<i64> {
    crate::to_i64(n, "a piece lies beyond SQLite's range")
}

/// Pieces left out of a mixed frame. Only the first surviving piece
/// compresses and stores it. A frame with no survivors costs no write.
#[derive(Default, Clone)]
struct StoredFrame {
    row: Option<i64>,
    omitted: Vec<Range<u64>>,
}

impl StoredFrame {
    fn store(&mut self, conn: &Connection, group: &Group) -> Result<i64> {
        if let Some(row) = self.row {
            return Ok(row);
        }
        let row = if self.omitted.is_empty() {
            store(conn, group)?
        } else {
            let omitted = &mut self.omitted;
            omitted.sort_unstable_by_key(|range| range.start);
            let decoded = decode(&group.body)?;
            let mut retained = Vec::new();
            let mut cursor = 0;
            for range in omitted.iter() {
                let start = usize::try_from(range.start).map_err(|error| {
                    StoreError::internal(format!("piece offset is too large: {error}"))
                })?;
                let end = usize::try_from(range.end).map_err(|error| {
                    StoreError::internal(format!("piece offset is too large: {error}"))
                })?;
                retained.extend(
                    decoded
                        .get(cursor..start)
                        .ok_or_else(|| StoreError::internal("omitted pieces overlap"))?,
                );
                if end < start || end > decoded.len() {
                    return Err(StoreError::internal("omitted piece is outside its group"));
                }
                cursor = end;
            }
            retained.extend(&decoded[cursor..]);
            store(conn, &Group::compress(&retained)?)?
        };
        self.row = Some(row);
        Ok(row)
    }

    fn start(&self, piece: PieceLocation) -> Result<u64> {
        let mut removed = 0;
        for range in &self.omitted {
            if range.end <= piece.start {
                removed += range.end - range.start;
            } else if range.start < piece.start + piece.length {
                return Err(StoreError::internal(
                    "a retained piece overlaps shared content",
                ));
            } else {
                break;
            }
        }
        Ok(piece.start - removed)
    }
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
/// bytes is shared.
pub(crate) fn store(conn: &Connection, group: &Group) -> Result<i64> {
    use crate::row_keys::{self, Keyed};
    if let Some(id) = row_keys::find_one(conn, Keyed::Group, &group.hash)? {
        return Ok(id);
    }
    let length = crate::to_i64(group.body.len() as u64, "a content group's length")?;
    match append(conn, &group.body)? {
        Some(at) => conn
            .prepare_cached("INSERT INTO content_group(hash,at,length) VALUES (?1,?2,?3)")?
            .execute(rusqlite::params![group.hash.as_slice(), at, length])?,
        // An index in memory has no file beside it.
        None => conn
            .prepare_cached("INSERT INTO content_group(hash,length,body) VALUES (?1,?2,?3)")?
            .execute(rusqlite::params![group.hash.as_slice(), length, group.body])?,
    };
    Ok(conn.last_insert_rowid())
}

/// The content file of the index at `index_db`.
pub(crate) fn file_path(index_db: &std::path::Path) -> std::path::PathBuf {
    crate::index::file::with_suffix(index_db, CONTENT_SUFFIX)
}

/// What the content file's name adds to its index's.
pub(crate) const CONTENT_SUFFIX: &str = "-content";

/// The content file of `conn`'s index; none for an index in memory.
fn file_of(conn: &Connection) -> Option<std::path::PathBuf> {
    conn.path()
        .filter(|path| !path.is_empty())
        .map(|path| file_path(std::path::Path::new(path)))
}

/// A content file this thread appends to.
struct Appended {
    file: std::fs::File,
    /// The file's identity when it was opened: an index built again has a
    /// new file under the same name.
    inode: u64,
    unsynced: bool,
    directory_unsynced: bool,
}

thread_local! {
    static APPENDED: RefCell<std::collections::HashMap<std::path::PathBuf, Appended>> =
        RefCell::new(std::collections::HashMap::new());
}

/// Appends `body` to the content file of `conn`'s index; where it starts.
/// The caller holds the index's write lock, so one thread appends at a time.
fn append(conn: &Connection, body: &[u8]) -> Result<Option<i64>> {
    use std::io::{Seek as _, Write as _};
    use std::os::unix::fs::MetadataExt as _;
    let Some(path) = file_of(conn) else {
        return Ok(None);
    };
    APPENDED.with(|held| {
        let mut held = held.borrow_mut();
        let current = std::fs::metadata(&path).ok().map(|file| file.ino());
        if held
            .get(&path)
            .is_none_or(|appended| Some(appended.inode) != current)
        {
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)?;
            let inode = file.metadata()?.ino();
            held.insert(
                path.clone(),
                Appended {
                    file,
                    inode,
                    unsynced: false,
                    directory_unsynced: true,
                },
            );
        }
        let appended = held.get_mut(&path).expect("opened above");
        let at = appended.file.seek(std::io::SeekFrom::End(0))?;
        appended.file.write_all(body)?;
        appended.unsynced = true;
        Ok(Some(crate::to_i64(at, "a content group's place")?))
    })
}

/// Syncs what this thread appended to the content file of the index at
/// `index_db` and has not synced yet. A connection that writes an index
/// calls it before each commit ([`sync_before_commits`]).
fn sync_appended(path: &std::path::Path) -> std::io::Result<()> {
    APPENDED.with(|held| {
        if let Some(appended) = held.borrow_mut().get_mut(path)
            && appended.unsynced
        {
            appended.file.sync_data()?;
            // A commit must survive losing power even when it names the
            // first group in a newly created content file.
            if appended.directory_unsynced
                && let Some(dir) = path.parent()
            {
                std::fs::File::open(dir)?.sync_all()?;
                appended.directory_unsynced = false;
            }
            appended.unsynced = false;
        }
        Ok(())
    })
}

/// Makes every commit of `conn`, a connection that writes the index at
/// `index_db`, sync the content file first. A sync that fails turns the
/// commit into a rollback.
pub(crate) fn sync_before_commits(conn: &Connection) -> rusqlite::Result<()> {
    let Some(path) = file_of(conn) else {
        return Ok(());
    };
    conn.commit_hook(Some(move || match sync_appended(&path) {
        Ok(()) => false,
        Err(error) => {
            crate::log!(error, "syncing the index's content file: {error}");
            true
        }
    }))
}

/// The content file a connection reads groups from, opened at its first
/// read.
struct ReadFile {
    path: Option<std::path::PathBuf>,
    file: std::sync::Mutex<Option<std::fs::File>>,
}

impl ReadFile {
    fn read(&self, at: i64, length: i64) -> Result<Vec<u8>> {
        use std::os::unix::fs::FileExt as _;
        let missing = "a content group's bytes are not in the content file";
        let path = self
            .path
            .as_ref()
            .ok_or_else(|| StoreError::stored(0, missing))?;
        let at = u64::try_from(at)
            .map_err(|error| StoreError::stored(0, format!("invalid content offset: {error}")))?;
        let mut body = vec![
            0;
            usize::try_from(length).map_err(|error| StoreError::stored(
                0,
                format!("invalid content length: {error}")
            ))?
        ];
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        // The file opened first may predate the index's first group, or be
        // the file of an index since built again: it is opened again once.
        for attempt in 0..2 {
            if file.is_none() || attempt == 1 {
                *file = Some(
                    std::fs::File::open(path)
                        .map_err(|error| StoreError::stored(0, format!("{missing}: {error}")))?,
                );
            }
            match file
                .as_ref()
                .expect("opened above")
                .read_exact_at(&mut body, at)
            {
                Ok(()) => return Ok(body),
                Err(error) if attempt == 1 => {
                    return Err(StoreError::stored(0, format!("{missing}: {error}")));
                }
                Err(_) => continue,
            }
        }
        Err(StoreError::stored(0, missing))
    }
}

/// Registers `pl_group_body(body, at, length)` on `conn`: a content group's
/// bytes, from its row where the row holds them, else from the content file
/// of `conn`'s index.
pub(crate) fn register_group_body(conn: &Connection) -> rusqlite::Result<()> {
    let file = ReadFile {
        path: file_of(conn),
        file: std::sync::Mutex::new(None),
    };
    conn.create_scalar_function(
        "pl_group_body",
        3,
        rusqlite::functions::FunctionFlags::SQLITE_UTF8
            | rusqlite::functions::FunctionFlags::SQLITE_DETERMINISTIC,
        move |ctx| {
            if let Some(body) = ctx.get_raw(0).as_blob_or_null()? {
                return Ok(Some(body.to_vec()));
            }
            let (Some(at), Some(length)) = (ctx.get::<Option<i64>>(1)?, ctx.get::<Option<i64>>(2)?)
            else {
                return Ok(None);
            };
            file.read(at, length)
                .map(Some)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))
        },
    )
}

/// The rows of one list of prepared groups, each stored when a row first
/// names it.
pub(crate) struct StoredGroupRows<'g> {
    groups: &'g Groups,
    frames: Vec<StoredFrame>,
}

impl<'g> StoredGroupRows<'g> {
    pub(crate) fn new(groups: &'g Groups) -> Self {
        Self {
            groups,
            frames: vec![StoredFrame::default(); groups.0.len()],
        }
    }

    /// Finish selection before the first piece of this frame is placed.
    pub(crate) fn omit(&mut self, piece: PieceLocation) {
        let frame = &mut self.frames[piece.group];
        debug_assert!(frame.row.is_none());
        frame.omitted.push(piece.start..piece.start + piece.length);
    }

    /// The stored row of a prepared piece's group, and where the piece lies.
    pub(crate) fn place(
        &mut self,
        conn: &Connection,
        placed: PieceLocation,
    ) -> Result<ContentRange> {
        let frame = &mut self.frames[placed.group];
        let row = frame.store(conn, self.groups.get(placed.group)?)?;
        let start = frame.start(placed)?;
        Ok(ContentRange {
            group: row,
            start: to_i64(start)?,
            length: to_i64(placed.length)?,
        })
    }
}

/// A stored piece: its group's row, start and length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ContentRange {
    pub(crate) group: i64,
    pub(crate) start: i64,
    pub(crate) length: i64,
}

crate::row::row! {
    /// A stored piece that may be followed by a second one, its data: a block's
    /// body and its structured value, or an event's fields and its data.
    #[derive(Copy, Eq)]
    pub(crate) struct ContentPiece {
        pub(crate) group: i64,
        pub(crate) start: i64,
        pub(crate) length: i64,
        pub(crate) data_length: Option<i64>,
    }

    statements {
        pub(crate) const BLOCK = "SELECT content_group AS [group], content_start AS start,
            content_length AS length, data_length FROM block WHERE pk=?1";
    }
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

/// SQL for the JSON text of the body of the block or event statement `{r}`: a
/// block with its text moved out, or an event's fields.
pub(crate) const BODY_SQL: &str =
    "(SELECT pl_text_at(pl_group_body({r}_g.body,{r}_g.at,{r}_g.length),{r}.content_start,{r}.content_length)
 FROM content_group {r}_g WHERE {r}_g.id={r}.content_group)";
/// Event query units bind the chosen statement as `{r}p`.
pub(crate) const EVENT_DATA_SQL: &str =
    "(SELECT pl_text_at(pl_group_body({r}_g.body,{r}_g.at,{r}_g.length),{r}p.content_start+{r}p.content_length,{r}p.data_length)
 FROM content_group {r}_g WHERE {r}_g.id={r}p.content_group AND {r}p.data_length IS NOT NULL)";
/// [`BODY_SQL`] as bytes.
pub(crate) const BODY_BYTES_SQL: &str =
    "(SELECT pl_content(pl_group_body({r}_g.body,{r}_g.at,{r}_g.length),{r}.content_start,{r}.content_length)
 FROM content_group {r}_g WHERE {r}_g.id={r}.content_group)";
/// The data after the encoded body of an event statement, as bytes.
pub(crate) const DATA_BYTES_SQL: &str =
    "(SELECT pl_content(pl_group_body({r}_g.body,{r}_g.at,{r}_g.length),{r}.content_start+{r}.content_length,{r}.data_length)
 FROM content_group {r}_g WHERE {r}_g.id={r}.content_group AND {r}.data_length IS NOT NULL)";

/// One of the SQL expressions above for the row named `row`.
pub(crate) fn sql_for(expression: &str, row: &str) -> String {
    expression.replace("{r}", row)
}

/// Removes a group once no text and no statement of a message or event
/// names it. The session rows name only pieces of the statements present,
/// so a group no statement names is named by nothing.
pub(crate) fn release(conn: &Connection, group: i64) -> Result<()> {
    conn.prepare_cached(
        "DELETE FROM content_group WHERE id=?1
         AND NOT EXISTS(SELECT 1 FROM text WHERE group_id=?1)
         AND NOT EXISTS(SELECT 1 FROM message_parse WHERE content_group=?1)
         AND NOT EXISTS(SELECT 1 FROM event_parse WHERE content_group=?1)",
    )?
    .execute([group])?;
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
    let group = store(conn, &Group::compress(&bytes)?)?;
    Ok(ContentPiece {
        group,
        start: 0,
        length: body.len() as i64,
        data_length: data.map(|data| data.len() as i64),
    })
}

/// Points row `pk` of `table` (`block` or `event_parse`) at a new piece holding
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

/// Points the rows of `table` (`block` or `event_parse`) matching `condition` at a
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

/// Reads stored pieces by their group's key on one connection. Groups never
/// change, so pieces read in turn can share their decoded group.
#[derive(Default)]
pub(crate) struct Reader {
    last: Option<(i64, Vec<u8>)>,
    prior: Option<(i64, Vec<u8>)>,
    groups: Vec<Option<(i64, Vec<u8>)>>,
    resident: Option<Arc<ResidentGroups>>,
    held: Option<(i64, Arc<Vec<u8>>)>,
}

impl Reader {
    pub(crate) fn with_resident(groups: Arc<ResidentGroups>) -> Self {
        Self {
            resident: Some(groups),
            ..Self::default()
        }
    }

    /// Composition reads overlapping parses in turn. Keep several small
    /// groups available, at most 4 MiB besides the current large piece.
    pub(crate) fn with_group_cache() -> Self {
        Self {
            groups: vec![None; 64],
            ..Self::default()
        }
    }

    /// Keeps only the small groups packed from several pieces between messages.
    pub(crate) fn release_large_group(&mut self) {
        if self
            .last
            .as_ref()
            .is_some_and(|(_, bytes)| bytes.len() > GROUP_BYTES)
        {
            self.last = None;
        }
    }

    pub(crate) fn bytes(&mut self, conn: &Connection, stretch: ContentRange) -> Result<&[u8]> {
        let slot = (!self.groups.is_empty())
            .then(|| stretch.group.rem_euclid(self.groups.len() as i64) as usize);
        let holds = |entry: &Option<(i64, Vec<u8>)>| {
            entry.as_ref().is_some_and(|(id, _)| *id == stretch.group)
        };
        // A transcript alternates its block bodies and their text groups.
        if holds(&self.prior) {
            std::mem::swap(&mut self.prior, &mut self.last);
            if self
                .prior
                .as_ref()
                .is_some_and(|(_, bytes)| bytes.len() > GROUP_BYTES)
            {
                self.prior = None;
            }
        }
        let decoded = if let Some(slot) = slot
            && holds(&self.groups[slot])
        {
            self.groups[slot]
                .as_ref()
                .expect("cached group")
                .1
                .as_slice()
        } else if holds(&self.last) {
            self.last.as_ref().expect("last group").1.as_slice()
        } else if self
            .held
            .as_ref()
            .is_some_and(|(id, _)| *id == stretch.group)
        {
            self.held.as_ref().expect("held group").1.as_slice()
        } else if let Some(bytes) = self
            .resident
            .as_ref()
            .and_then(|groups| groups.get(stretch.group))
        {
            self.held.insert((stretch.group, bytes)).1.as_slice()
        } else {
            let decoded = read_group(conn, stretch.group)?;
            if let Some(slot) = slot
                && decoded.len() <= GROUP_BYTES
            {
                self.groups[slot]
                    .insert((stretch.group, decoded))
                    .1
                    .as_slice()
            } else {
                self.prior = self
                    .last
                    .take()
                    .filter(|(_, bytes)| bytes.len() <= GROUP_BYTES);
                self.last.insert((stretch.group, decoded)).1.as_slice()
            }
        };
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

    pub(crate) fn text(&mut self, conn: &Connection, stretch: ContentRange) -> Result<String> {
        Ok(std::str::from_utf8(self.bytes(conn, stretch)?)
            .map_err(|error| {
                StoreError::stored(0, format!("a stored text is not valid UTF-8: {error}"))
            })?
            .to_owned())
    }
}

fn read_group(conn: &Connection, group: i64) -> Result<Vec<u8>> {
    let body: Vec<u8> = conn
        .value(
            "SELECT pl_group_body(body,at,length) FROM content_group WHERE id=?1",
            [group],
        )?
        .ok_or_else(|| StoreError::stored(0, "a stored piece names no group"))?;
    decode(&body)
}

thread_local! {
    /// Each worker reuses its compression context: creating one per group
    /// costs more than compressing a small group.
    static COMPRESSOR: RefCell<Option<zstd::bulk::Compressor<'static>>> = const { RefCell::new(None) };
    /// The compressed and decoded bytes of the group this thread last read
    /// by its body. Groups are compared by their bytes, so the entry is right
    /// for any connection and any snapshot.
    static LAST_GROUP: RefCell<(Vec<u8>, Vec<u8>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// The bytes at `start..start + length` of the group `body`. Consecutive
/// reads from one group decode it once.
pub(crate) fn slice(body: &[u8], start: i64, length: i64) -> Result<Vec<u8>> {
    with_slice(body, start, length, |piece| Ok(piece.to_vec()))
}

fn with_slice<T>(
    body: &[u8],
    start: i64,
    length: i64,
    read: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    let range = range(start, length)?;
    LAST_GROUP.with(|last| {
        let mut last = last.borrow_mut();
        if last.0 != body {
            let decoded = decode(body)?;
            if decoded.len() > KEPT_GROUP_BYTES {
                return read(within(&decoded, range)?);
            }
            *last = (body.to_vec(), decoded);
        }
        read(within(&last.1, range)?)
    })
}

/// The text at `start..start + length` of the group `body`.
pub(crate) fn text(body: &[u8], start: i64, length: i64) -> Result<String> {
    String::from_utf8(slice(body, start, length)?).map_err(|error| {
        StoreError::stored(0, format!("a stored text is not valid UTF-8: {error}"))
    })
}

pub(crate) fn decode(body: &[u8]) -> Result<Vec<u8>> {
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
/// varints, then the parts one after another. Returns the offset of the
/// first part along with the bytes.
pub(crate) fn join_parts(parts: &[impl AsRef<[u8]>]) -> (Vec<u8>, usize) {
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.as_ref().len() + 3).sum::<usize>() + 3);
    crate::row::put_varint(parts.len() as u64, &mut out);
    for part in parts {
        crate::row::put_varint(part.as_ref().len() as u64, &mut out);
    }
    let start = out.len();
    for part in parts {
        out.extend_from_slice(part.as_ref());
    }
    (out, start)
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
