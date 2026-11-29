//! The segment log: blobs appended to segment files of the shared container
//! under `archive/segments/`, one sync for every put waiting together. The
//! segment new bytes go to is the one with the largest name in
//! `inputs.segment_file`; once its committed length reaches
//! [`SEGMENT_TARGET`], the next group starts the next segment
//! (`00000001.seg`, `00000002.seg`, ...). A group is never split across
//! segments, so a segment can end past the target by one group.
//!
//! `inputs.segment_file` names how far each segment is committed, and what
//! lies past that length when the current segment opens is cut off: the tail
//! of a put that a crash stopped before its rows committed, which no row
//! names and no caller was told is stored. The container cannot tell whole
//! frames past the end from a torn one without reading its own frame format,
//! so the open does not try: it compares the length the record names with the
//! largest length any commit recorded, which the thread writes beside the
//! segments (`committed-length`) after each commit, unsynced. A segment past
//! the record's length by more than one put in flight therefore means
//! `inputs.db` is older than its segment (put back from a copy), and the open
//! stops, naming both lengths, instead of cutting off bytes a newer record
//! named. That file lagging behind after a power loss only ever lets the open
//! cut what it would have cut anyway. Older segments are complete: a file
//! shorter than its committed length is refused as damaged.
use super::{ByteStore, StoredGroup};
use crate::paths::{HomePaths, SEGMENT_TARGET, segment_name, segment_number};
use crate::{Archive, Result, StoreError};
use rusqlite::Connection;
use std::os::unix::fs::FileExt as _;
use std::time::Instant;

/// The segment log of an archive, written by its own thread.
pub struct Segments {
    thread: super::PutThread,
}

impl Segments {
    /// Opens the archive's current segment, cutting an uncommitted tail, and
    /// starts the thread that appends to it. A segment holding bytes past the
    /// length its record names that a newer record committed stops the open.
    pub fn start(archive: &Archive) -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        crate::source::attach(
            &conn,
            &archive.paths,
            &[crate::source::ArchiveSchema::Inputs],
        )?;
        let (number, writer) = open(&conn, &archive.paths)?;
        drop(conn);
        let home = SegmentHome {
            paths: archive.paths.clone(),
            number,
            writer: Some(writer),
        };
        Ok(Self {
            thread: super::PutThread::start(archive, "polylogue-segments", home)?,
        })
    }
}

impl super::Bytes for Segments {
    fn put_all(&self, blobs: Vec<super::PreparedBlob>) -> Result<super::PutResult> {
        self.thread.put_all(blobs)
    }

    fn stage_all(&self, blobs: Vec<super::PreparedBlob>) -> Result<super::StagedBlobs> {
        self.thread.stage_all(blobs)
    }

    fn open(
        &self,
        hash: &polylogue_model::BlobHash,
        range: std::ops::Range<u64>,
    ) -> Result<Box<dyn std::io::Read + Send>> {
        self.thread.open(hash, range)
    }

    fn close(&self) {
        self.thread.stop();
    }
}

struct SegmentHome {
    paths: HomePaths,
    /// The number of the segment being appended to.
    number: u32,
    /// `None` after a failure or a rotation, until the next put opens it.
    writer: Option<hashed_blobs::SegmentWriter>,
}

impl ByteStore for SegmentHome {
    fn store(&mut self, conn: &Connection, blobs: Vec<super::PreparedBlob>) -> Result<StoredGroup> {
        let append = Instant::now();
        if self.writer.is_none() {
            let (number, writer) = open(conn, &self.paths)?;
            self.number = number;
            self.writer = Some(writer);
        }
        let writer = self.writer.as_mut().expect("opened segment writer");
        let prepared = blobs.into_iter().map(super::PreparedBlob::into_prepared);
        // Only this put thread records blobs. The group already checked
        // these hashes against its catalog before opening their encodings.
        let pending = writer.append_group(prepared, |_| Ok(None))?;
        let append_seconds = append.elapsed().as_secs_f64();
        crate::fault::check("segment.after_append", "")?;
        let wait = Instant::now();
        let synced = pending.wait()?;
        let sync_wait_seconds = wait.elapsed().as_secs_f64();
        crate::fault::check("segment.after_sync", "")?;
        Ok(StoredGroup {
            extents: synced.extents.clone(),
            end: Some((segment_name(self.number), synced.end)),
            syncs: synced.metrics.syncs,
            bytes_written: synced.metrics.appended_bytes,
            append_seconds,
            sync_wait_seconds,
            acknowledge: Some(synced),
        })
    }

    fn recorded(&mut self, stored: StoredGroup) -> Result<()> {
        let synced = stored
            .acknowledge
            .ok_or_else(|| StoreError::internal("a segment group without its sync"))?;
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| StoreError::internal("a recorded group without its segment"))?;
        writer.acknowledge(&synced)?;
        record_length(&self.paths, synced.end)?;
        if synced.end >= SEGMENT_TARGET {
            // The next group starts the next segment. Its committed length is
            // 0 until a commit names it, so a crash before then cuts nothing a
            // record names.
            self.writer = None;
            record_length(&self.paths, 0)?;
            crate::fault::check("segment.after_rotation", "")?;
            let number = self.number + 1;
            self.number = number;
            self.writer = Some(open_writer(&self.paths, number, 0)?);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.writer = None;
    }
}

/// Opens the current segment at the length the record names, as the module
/// documentation describes; returns its number and writer.
fn open(conn: &Connection, paths: &HomePaths) -> Result<(u32, hashed_blobs::SegmentWriter)> {
    let mut segments = Vec::new();
    {
        let mut statement =
            conn.prepare("SELECT name, committed_length FROM inputs.segment_file ORDER BY name")?;
        let mut rows = statement.query([])?;
        while let Some(row) = rows.next()? {
            let name: String = row.get(0)?;
            let number = segment_number(&name)
                .ok_or_else(|| StoreError::stored(0, format!("segment name {name:?}")))?;
            let length = u64::try_from(row.get::<_, i64>(1)?)
                .map_err(|_| StoreError::stored(1, "negative committed segment length"))?;
            segments.push((number, length));
        }
    }
    let Some(&(current, end)) = segments.last() else {
        return Ok((1, open_checked(paths, 1, 0)?));
    };
    for &(number, length) in &segments[..segments.len() - 1] {
        if file_length(paths, number)? < length {
            return Err(damaged(number, length, file_length(paths, number)?));
        }
    }
    if end >= SEGMENT_TARGET {
        // A crash after the rotation of the current segment and before any
        // commit named the next one.
        if file_length(paths, current)? < end {
            return Err(damaged(current, end, file_length(paths, current)?));
        }
        record_length(paths, 0)?;
        return Ok((current + 1, open_writer(paths, current + 1, 0)?));
    }
    Ok((current, open_checked(paths, current, end)?))
}

/// The current segment's writer at `end`, unless bytes past it were named by
/// a newer record.
fn open_checked(paths: &HomePaths, number: u32, end: u64) -> Result<hashed_blobs::SegmentWriter> {
    let length = file_length(paths, number)?;
    if length > end
        && let Some(recorded) = recorded_length(paths)?
        && recorded > end
    {
        return Err(StoreError::Blobs(hashed_blobs::Error::Corrupt {
            segment: segment_name(number),
            offset: end,
            len: length - end,
            what: format!(
                "the segment holds {length} bytes and inputs.db names {end} of them; \
                 bytes up to {recorded} were committed by a newer inputs.db, so this one \
                 is older than its segment and nothing is cut off"
            ),
        }));
    }
    open_writer(paths, number, end)
}

fn open_writer(paths: &HomePaths, number: u32, end: u64) -> Result<hashed_blobs::SegmentWriter> {
    Ok(hashed_blobs::SegmentWriter::open(
        &paths.archive_dir(),
        &segment_name(number),
        end,
        &[],
        0o600,
    )?)
}

fn file_length(paths: &HomePaths, number: u32) -> Result<u64> {
    match std::fs::metadata(paths.segment(number)) {
        Ok(metadata) => Ok(metadata.len()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(error) => Err(error.into()),
    }
}

fn damaged(number: u32, committed: u64, length: u64) -> StoreError {
    StoreError::Blobs(hashed_blobs::Error::Corrupt {
        segment: segment_name(number),
        offset: length,
        len: committed - length,
        what: format!(
            "the segment holds {length} bytes and inputs.db names {committed}: \
             a completed segment is shorter than its record"
        ),
    })
}

fn recorded_length(paths: &HomePaths) -> Result<Option<u64>> {
    match std::fs::read(paths.segment_committed_length()) {
        Ok(bytes) => Ok(<[u8; 8]>::try_from(bytes.as_slice())
            .ok()
            .map(u64::from_le_bytes)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Written after the commit that recorded `length` was synced, so it never
/// names more than a synced record does; 0 when a new segment starts.
fn record_length(paths: &HomePaths, length: u64) -> Result<()> {
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(paths.segment_committed_length())?;
    file.write_all_at(&length.to_le_bytes(), 0)?;
    Ok(())
}
