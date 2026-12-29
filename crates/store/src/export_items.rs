//! Export items sorted in a SQLite database: a temporary one
//! ([`ExportItems::new`]), or one kept in a directory so staging can resume
//! after a stop ([`ExportItems::in_directory`]).
use crate::ConnExt as _;
use crate::OptionExt as _;
use crate::chain_names::StagedNames;
use crate::{Result, StoreError};
use polylogue_model::{MessageId, Output, SessionId};
use polylogue_sources::chain_names::SettleError;
use rusqlite::{Connection, OptionalExtension, params};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// Items shorter than this are kept as they are, not compressed.
const SMALL_ITEM: usize = 4096;
/// The tag before an item kept as it is.
const RAW: u8 = 0;
/// The tag before a compressed item.
const COMPRESSED: u8 = 1;

pub struct ExportItems {
    db: Connection,
    payload: File,
    ordinal: i64,
    cursor: Option<(Vec<u8>, i64)>,
    order: Order,
    scan_group: Option<(i64, u64)>,
    kept: bool,
    names_started: bool,
}

/// Closed scan orders over the same staged payload bytes. `Grouped` reads
/// only the items pushed with a group key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    Primary,
    Grouped,
}

pub struct ExportItem {
    pub range: Range<u64>,
    pub reader: Box<dyn Read>,
}

struct RangeReader {
    file: File,
    offset: u64,
    end: u64,
}

impl Read for RangeReader {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        let length = (self.end - self.offset).min(bytes.len() as u64) as usize;
        let n = self.file.read_at(&mut bytes[..length], self.offset)?;
        self.offset += n as u64;
        Ok(n)
    }
}

impl ExportItems {
    pub fn new() -> Result<Self> {
        Self::open(Connection::open("")?, tempfile::tempfile()?, false)
    }

    /// Kept scratch uses the same single compressed payload and ordering
    /// database. Opening it again resumes the staged records, never the cursor.
    pub fn in_directory(directory: &Path) -> Result<Self> {
        fs::create_dir_all(directory)?;
        let db = Connection::open(directory.join("items.db"))?;
        let payload = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(directory.join("payload.zst"))?;
        Self::open(db, payload, true)
    }

    fn open(db: Connection, payload: File, kept: bool) -> Result<Self> {
        db.execute_batch(if kept {
            "PRAGMA synchronous=FULL;"
        } else {
            "PRAGMA synchronous=OFF;"
        })?;
        db.execute_batch("PRAGMA journal_mode=DELETE; PRAGMA cache_size=-1024;
            PRAGMA mmap_size=0; PRAGMA temp_store=FILE;
            CREATE TABLE IF NOT EXISTS item(ordinal INTEGER PRIMARY KEY, source_key TEXT UNIQUE, sort BLOB NOT NULL, grouped_sort BLOB,
                start INTEGER NOT NULL, end INTEGER NOT NULL, compressed_start INTEGER NOT NULL, compressed_end INTEGER NOT NULL);
            CREATE INDEX IF NOT EXISTS item_order ON item(sort,ordinal);
            CREATE INDEX IF NOT EXISTS item_grouped_order ON item(grouped_sort,ordinal) WHERE grouped_sort IS NOT NULL;
            CREATE TABLE IF NOT EXISTS message_first_session(message TEXT PRIMARY KEY,session TEXT NOT NULL) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS previous(session TEXT PRIMARY KEY,message TEXT NOT NULL) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,rank BLOB NOT NULL,data BLOB NOT NULL) WITHOUT ROWID; BEGIN;")?;
        let ordinal = db.scalar("SELECT COALESCE(MAX(ordinal)+1,0) FROM item", [])?;
        Ok(Self {
            db,
            payload,
            ordinal,
            cursor: None,
            order: Order::Primary,
            scan_group: None,
            kept,
            names_started: false,
        })
    }

    /// One scan owns the names of all its deliveries. Never persist them
    /// with a resumable package's ordering or payload.
    pub fn settle_names(
        &mut self,
        out: &mut Output,
    ) -> std::result::Result<(), SettleError<StoreError>> {
        if self.kept {
            return Err(SettleError::Lookup(StoreError::internal(
                "export names require temporary items",
            )));
        }
        if !self.names_started {
            StagedNames::create(&self.db).map_err(SettleError::Lookup)?;
            self.names_started = true;
        }
        StagedNames::on(&self.db).settle_from(out, 0)
    }

    fn ensure_no_open_scan(&self) -> Result<()> {
        if self.scan_group.is_some() {
            return Err(StoreError::internal("export scan group is incomplete"));
        }
        Ok(())
    }

    /// Commit ordering only after its referenced compressed bytes are on disk.
    /// This is also used before keeping a failed client's working directory.
    pub fn checkpoint(&mut self) -> Result<()> {
        self.ensure_no_open_scan()?;
        self.payload.sync_data()?;
        self.db.execute_batch("COMMIT; BEGIN;")?;
        Ok(())
    }

    pub fn close(mut self) -> Result<()> {
        self.checkpoint()?;
        self.kept = false;
        Ok(())
    }

    /// Stage original bytes and their range before reading ordered items.
    /// Reusing a source key replaces its bytes and ordering; `None` keeps each item.
    pub fn push(
        &mut self,
        range: Range<u64>,
        key: Vec<u8>,
        source_key: Option<&str>,
        raw: &[u8],
    ) -> Result<()> {
        self.push_item(range, key, None, source_key, raw)
    }

    /// Stage an item that [`Order::Grouped`] also reads, by `group_key`.
    /// Both orders share one compressed payload and source identity.
    pub fn push_grouped(
        &mut self,
        range: Range<u64>,
        key: Vec<u8>,
        group_key: Vec<u8>,
        source_key: Option<&str>,
        raw: &[u8],
    ) -> Result<()> {
        self.push_item(range, key, Some(group_key), source_key, raw)
    }

    fn push_item(
        &mut self,
        range: Range<u64>,
        key: Vec<u8>,
        group_key: Option<Vec<u8>>,
        source_key: Option<&str>,
        raw: &[u8],
    ) -> Result<()> {
        let start = self.payload.seek(SeekFrom::End(0))?;
        // A tag byte, then the item: a small item as it is, a larger one
        // compressed. A compressor per small item cost more than the item.
        if raw.len() < SMALL_ITEM {
            self.payload.write_all(&[RAW])?;
            self.payload.write_all(raw)?;
        } else {
            self.payload.write_all(&[COMPRESSED])?;
            let mut encoder = zstd::stream::write::Encoder::new(&mut self.payload, 3)?;
            encoder.write_all(raw)?;
            encoder.finish()?;
        }
        let end = self.payload.stream_position()?;
        self.db
            .prepare_cached(
                "INSERT INTO item VALUES (?1,?2,?3,?4,?5,?6,?7,?8)
             ON CONFLICT(source_key) DO UPDATE SET ordinal=excluded.ordinal,sort=excluded.sort,grouped_sort=excluded.grouped_sort,
                start=excluded.start,end=excluded.end,compressed_start=excluded.compressed_start,
                compressed_end=excluded.compressed_end",
            )?
            .execute(params![
                self.ordinal,
                source_key,
                key,
                group_key,
                range.start as i64,
                range.end as i64,
                start as i64,
                end as i64
            ],
        )?;
        self.ordinal += 1;
        Ok(())
    }

    /// Restarts traversal without rereading or duplicating staged bytes.
    pub fn reset(&mut self, order: Order) -> Result<()> {
        self.ensure_no_open_scan()?;
        self.order = order;
        self.cursor = None;
        Ok(())
    }

    pub fn source_item(&self, source_key: &str) -> Result<Option<ExportItem>> {
        let row = self
            .db
            .query_row(
                "SELECT start,end,compressed_start,compressed_end FROM item WHERE source_key=?1",
                [source_key],
                |r| <(i64, i64, i64, i64)>::try_from(r),
            )
            .optional()?;
        row.map(|(start, end, compressed_start, compressed_end)| {
            self.item(start, end, compressed_start, compressed_end)
        })
        .transpose()
    }

    pub fn next_item(&mut self) -> Result<Option<ExportItem>> {
        self.ensure_no_open_scan()?;
        let (sort, ordinal) = self.cursor.clone().unwrap_or((vec![], -1));
        let column = match self.order {
            Order::Primary => "sort",
            Order::Grouped => "grouped_sort",
        };
        // The next item with the same sort key, else the first with a larger
        // one: two seeks on the order's index. A row-value comparison seeks
        // only on the sort key and then walks every item that shares it, so
        // reading many items with one key (asset rows, items without times)
        // cost the square of their number.
        let next = |condition: &str,
                    values: &[&dyn rusqlite::ToSql]|
         -> Result<Option<(Vec<u8>, i64, ItemPlace)>> {
            Ok(self
                .db
                .prepare_cached(&format!(
                    "SELECT {column},ordinal,start,end,compressed_start,compressed_end
                     FROM item WHERE {condition} ORDER BY {column},ordinal LIMIT 1"
                ))?
                .query_row(values, |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        ItemPlace {
                            start: r.get(2)?,
                            end: r.get(3)?,
                            compressed_start: r.get(4)?,
                            compressed_end: r.get(5)?,
                        },
                    ))
                })
                .optional()?)
        };
        let row = match next(&format!("{column}=?1 AND ordinal>?2"), &[&sort, &ordinal])? {
            Some(row) => Some(row),
            None => next(&format!("{column}>?1"), &[&sort])?,
        };
        let Some((sort, ordinal, place)) = row else {
            return Ok(None);
        };
        self.cursor = Some((sort, ordinal));
        Ok(Some(self.item(
            place.start,
            place.end,
            place.compressed_start,
            place.compressed_end,
        )?))
    }

    fn item(
        &self,
        start: i64,
        end: i64,
        compressed_start: i64,
        compressed_end: i64,
    ) -> Result<ExportItem> {
        let mut tag = [0u8];
        self.payload
            .read_exact_at(&mut tag, compressed_start as u64)?;
        let file = RangeReader {
            file: self.payload.try_clone()?,
            offset: compressed_start as u64 + 1,
            end: compressed_end as u64,
        };
        let reader: Box<dyn Read> = if tag[0] == RAW {
            Box::new(file)
        } else {
            Box::new(zstd::stream::read::Decoder::new(file)?)
        };
        Ok(ExportItem {
            range: start as u64..end as u64,
            reader,
        })
    }

    /// One scan group can be accepted or discarded before ordered reading.
    pub fn begin_scan(&mut self) -> Result<()> {
        if self.scan_group.is_some() || self.cursor.is_some() {
            return Err(StoreError::internal(
                "an export scan group is already active or items are being read",
            ));
        }
        let at = self.payload.stream_position()?;
        self.db.execute_batch("SAVEPOINT scan_group")?;
        self.scan_group = Some((self.ordinal, at));
        Ok(())
    }
    pub fn commit_scan(&mut self) -> Result<()> {
        self.scan_group.or_internal("no export scan group")?;
        self.db.execute_batch("RELEASE scan_group")?;
        self.scan_group = None;
        Ok(())
    }
    pub fn rollback_scan(&mut self) -> Result<()> {
        let (ordinal, at) = self.scan_group.or_internal("no export scan group")?;
        self.db
            .execute_batch("ROLLBACK TO scan_group; RELEASE scan_group")?;
        self.payload.set_len(at)?;
        self.payload.seek(SeekFrom::Start(at))?;
        self.ordinal = ordinal;
        self.scan_group = None;
        Ok(())
    }

    pub fn stage_metadata(&mut self, key: &str, rank: &[u8], data: &[u8]) -> Result<()> {
        self.db
            .prepare_cached(
                "INSERT INTO metadata VALUES (?1,?2,?3)
             ON CONFLICT(key) DO UPDATE SET rank=excluded.rank,data=excluded.data
             WHERE excluded.rank < metadata.rank",
            )?
            .execute(params![key, rank, data])?;
        Ok(())
    }

    pub fn metadata(&self, key: &str) -> Result<Option<Vec<u8>>> {
        self.db
            .scalar_optional("SELECT data FROM metadata WHERE key=?1", [key])
    }

    pub fn remember_metadata(&mut self, key: &str, data: &[u8]) -> Result<()> {
        self.db
            .prepare_cached(
                "INSERT INTO metadata VALUES (?1,x'',?2)
             ON CONFLICT(key) DO UPDATE SET data=excluded.data",
            )?
            .execute(params![key, data])?;
        Ok(())
    }

    pub fn claim_native_id(
        &mut self,
        message: &str,
        session: &SessionId,
    ) -> Result<Option<SessionId>> {
        let inserted = self.db.execute(
            "INSERT OR IGNORE INTO message_first_session VALUES (?1,?2)",
            params![message, session.to_string()],
        )?;
        if inserted == 1 {
            return Ok(None);
        }
        let message_first_session: String = self.db.scalar(
            "SELECT session FROM message_first_session WHERE message=?1",
            [message],
        )?;
        SessionId::parse(&message_first_session)
            .map(Some)
            .map_err(crate::StoreError::stored_data)
    }
    pub fn last_message(&self, session: &SessionId) -> Result<Option<MessageId>> {
        let message: Option<String> = self.db.scalar_optional(
            "SELECT message FROM previous WHERE session=?1",
            [session.to_string()],
        )?;
        message
            .map(|id| MessageId::parse(&id).map_err(crate::StoreError::stored_data))
            .transpose()
    }
    pub fn set_last_message(&mut self, session: &SessionId, message: &MessageId) -> Result<()> {
        self.db.execute("INSERT INTO previous VALUES (?1,?2) ON CONFLICT(session) DO UPDATE SET message=excluded.message", params![session.to_string(),message.to_string()])?;
        Ok(())
    }
}

impl Drop for ExportItems {
    fn drop(&mut self) {
        if self.kept {
            if self.scan_group.is_some()
                && let Err(error) = self.rollback_scan()
            {
                crate::log!(error, "rolling back export scan: {error}");
            }
            if let Err(error) = self.checkpoint() {
                crate::log!(error, "checkpointing export: {error}");
            }
        }
    }
}

/// Where an item's bytes lie: its source range and its stored payload range.
struct ItemPlace {
    start: i64,
    end: i64,
    compressed_start: i64,
    compressed_end: i64,
}

#[cfg(test)]
#[path = "export_items/tests.rs"]
mod tests;
