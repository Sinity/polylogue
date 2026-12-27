//! The segment log: blobs appended to segment files of the shared container
//! under `archive/segments/`, one sync for every put waiting together. The
//! segment new bytes go to is the one with the largest name in
//! `inputs.segment_file`; once its committed length reaches
//! [`SEGMENT_TARGET`], the next group starts the next segment
//! (`00000001.seg`, `00000002.seg`, ...). A group is never split across
//! segments, so a segment can end past the target by one group.
//!
//! Only the segment selected for writing can have an unfinished append.
//! Every earlier segment must match its recorded length, and no file can
//! follow the selected segment until it has a committed group. Within the
//! selected segment, `committed-length` helps recognize bytes committed by
//! a newer copy of `inputs.db` before recovering an unfinished append.
use crate::paths::{HomePaths, SEGMENT_TARGET, segment_name, segment_number};
use crate::staging::PreparedBytes;
use crate::{Result, StoreError, WriteReport};
use rusqlite::Connection;
use std::time::Instant;

pub(crate) struct SegmentHome {
    paths: HomePaths,
    /// The number of the segment being appended to.
    number: u32,
    /// `None` after a failure or a rotation, until the next put opens it.
    writer: Option<hashed_blobs::SegmentWriter>,
    /// The committed length last recorded without a sync, which a clean
    /// stop records again durably.
    unsynced: Option<u64>,
}

impl SegmentHome {
    pub(crate) fn start(conn: &Connection, paths: &HomePaths) -> Result<Self> {
        let (number, writer) = open(conn, paths)?;
        Ok(Self {
            paths: paths.clone(),
            number,
            writer: Some(writer),
            unsynced: None,
        })
    }

    /// Records the committed length durably at a clean stop. Every commit
    /// is already synced; a record that cannot be written leaves an earlier
    /// length, as a crash would, so it is reported and nothing stops.
    pub(crate) fn close(&mut self) {
        if let Some(end) = self.unsynced.take()
            && let Err(error) = record_length(&self.paths, end, true)
        {
            crate::log!(
                warning,
                "could not record the committed segment length at the stop: {error}"
            );
        }
    }

    pub(super) fn store(
        &mut self,
        conn: &Connection,
        blobs: Vec<&PreparedBytes>,
        report: &mut WriteReport,
    ) -> Result<hashed_blobs::SyncedGroup> {
        let append = Instant::now();
        if self.writer.is_none() {
            let (number, writer) = open(conn, &self.paths)?;
            self.number = number;
            self.writer = Some(writer);
        }
        let writer = self.writer.as_mut().expect("opened segment writer");
        let prepared = blobs.into_iter().map(PreparedBytes::prepared);
        // Only the inputs writer records blobs. The group already checked
        // these hashes against its catalog before opening their encodings.
        let pending = writer.append_group(prepared, |_| Ok(None))?;
        let append_seconds = append.elapsed().as_secs_f64();
        crate::fault::check("segment.after_append", "")?;
        let wait = Instant::now();
        let synced = pending.wait()?;
        let sync_wait_seconds = wait.elapsed().as_secs_f64();
        crate::fault::check("segment.after_sync", "")?;
        report.segment_syncs = synced.metrics.syncs;
        report.segment_bytes_written = synced.metrics.appended_bytes;
        report.blobs_appended = synced.extents.len() as u64;
        report.archive_write.blob_append_seconds = append_seconds;
        report.archive_write.blob_sync_wait_seconds = sync_wait_seconds;
        Ok(synced)
    }

    pub(crate) fn catalog(
        &self,
        conn: &Connection,
        synced: &hashed_blobs::SyncedGroup,
    ) -> Result<()> {
        for extent in &synced.extents {
            if !crate::blobs::insert_extent(conn, extent)? {
                return Err(StoreError::internal(
                    "a new blob appeared during the commit",
                ));
            }
        }
        crate::blobs::record_committed_end(conn, &segment_name(self.number), synced.end)?;
        crate::fault::check("bytes.rows", "")
    }

    pub(crate) fn recorded(&mut self, synced: hashed_blobs::SyncedGroup) -> Result<()> {
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| StoreError::internal("a recorded group without its segment"))?;
        writer.acknowledge(&synced)?;
        // The group's commit is already visible. The record is not synced
        // here ([`record_length`]): a crash can leave it naming an earlier
        // commit's length, never a later one; rotation and a clean stop
        // sync it. A record that cannot be written stops writing for the
        // boot, like a failed sync.
        if let Err(error) = record_length(&self.paths, synced.end, false) {
            let failure = crate::storage_failure::StorageFailure::record_sync_failure(
                self.paths.segment_committed_length(),
                &error,
            );
            panic!("{failure}");
        }
        self.unsynced = Some(synced.end);
        if synced.end >= SEGMENT_TARGET {
            // Open the next segment when a group has bytes for it, through
            // the same checks as startup.
            self.writer = None;
            crate::fault::check("segment.after_rotation", "")?;
        }
        Ok(())
    }

    pub(crate) fn reset(&mut self) {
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
            let length = u64::try_from(row.get::<_, i64>(1)?).map_err(|error| {
                StoreError::stored(1, format!("negative committed segment length: {error}"))
            })?;
            segments.push((number, length));
        }
    }
    let (current, end) = segments.last().copied().unwrap_or((1, 0));
    let (next, append_at) = if end >= SEGMENT_TARGET {
        (current + 1, 0)
    } else {
        (current, end)
    };
    for entry in std::fs::read_dir(paths.segments_dir())? {
        let name = entry?.file_name();
        if let Some(number) = name
            .to_str()
            .and_then(|name| segment_number(&format!("segments/{name}")))
            && number > next
        {
            return Err(StoreError::stored_data(format!(
                "{} exists beyond the segment {} that inputs.db can write; restore matching archive files",
                segment_name(number),
                segment_name(next)
            )));
        }
    }
    for &(number, committed) in segments.iter().take_while(|(number, _)| *number < next) {
        let length = file_length(paths, number)?;
        if length < committed {
            return Err(damaged(number, committed, length));
        }
        if length > committed {
            return Err(StoreError::stored_data(format!(
                "completed segment {} holds {length} bytes and inputs.db names {committed}; restore matching archive files",
                segment_name(number)
            )));
        }
    }
    let writer = open_checked(paths, next, append_at)?;
    if next != current {
        record_length(paths, 0, true).map_err(|error| {
            StoreError::StorageFailed(crate::storage_failure::StorageFailure::record_sync_failure(
                paths.segment_committed_length(),
                &error,
            ))
        })?;
    }
    Ok((next, writer))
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
        paths.archive_dir(),
        segment_name(number),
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
        Ok(bytes) => {
            let record = <[u8; 8]>::try_from(bytes.as_slice()).map_err(|_| {
                StoreError::stored_data(format!(
                    "committed-length has {} bytes instead of 8; cannot discard a segment tail",
                    bytes.len()
                ))
            })?;
            Ok(Some(u64::from_le_bytes(record)))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Written after the commit that recorded `length` was synced, so it never
/// names more than a synced record does; 0 when a new segment starts.
///
/// With `durable` (a new segment, a clean stop) the file is replaced whole
/// and synced with its directory. After each commit it is only overwritten
/// in place, unsynced: one aligned 8-byte write inside one sector, so it is
/// never torn, and a crash can at worst leave an earlier commit's length.
/// Syncing it at every commit doubled a small capture's commit time, and a
/// replace without a sync still cost a third more on btrfs.
fn record_length(paths: &HomePaths, length: u64, durable: bool) -> Result<()> {
    let path = paths.segment_committed_length();
    if !durable {
        use std::os::unix::fs::FileExt as _;
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(crate::StoreError::at(&path))?;
        file.write_all_at(&length.to_le_bytes(), 0)
            .map_err(crate::StoreError::at(&path))?;
        return Ok(());
    }
    use std::io::Write as _;
    let staged = path.with_extension("new");
    let at = || crate::StoreError::at(&staged);
    let mut file = std::fs::File::create(&staged).map_err(at())?;
    file.write_all(&length.to_le_bytes()).map_err(at())?;
    file.sync_all().map_err(at())?;
    std::fs::rename(&staged, &path).map_err(crate::StoreError::at(&path))?;
    let directory = paths.segments_dir();
    std::fs::File::open(&directory)
        .and_then(|directory| directory.sync_all())
        .map_err(crate::StoreError::at(directory))?;
    Ok(())
}
