//! The hook command's per-process spool. Published paths retain their bytes
//! and name even if the writer cursor is lost or the installation rolls back.
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    os::unix::fs::{FileExt, OpenOptionsExt},
    path::{Path, PathBuf},
};

/// Bound the prefix the archive checks before reusing it. A longer event
/// gets its own segment and keeps its complete line.
pub(super) const SEGMENT_BYTES: u64 = 64 << 10;

fn writer_path(directory: &Path, process: u32) -> PathBuf {
    directory.join(".writers").join(process.to_string())
}

pub(super) fn path(directory: &Path, process: u32, segment: u64) -> PathBuf {
    directory.join(format!("{process}-{segment:020}.ndjson"))
}

pub(super) fn segments(directory: &Path, process: u32) -> io::Result<Vec<u64>> {
    let prefix = format!("{process}-");
    let mut segments = Vec::new();
    for entry in fs::read_dir(directory)? {
        let name = entry?.file_name();
        if let Some(number) = name
            .to_str()
            .and_then(|name| name.strip_prefix(&prefix))
            .and_then(|name| name.strip_suffix(".ndjson"))
            .filter(|number| number.len() == 20)
            .and_then(|number| number.parse().ok())
        {
            segments.push(number);
        }
    }
    segments.sort_unstable();
    Ok(segments)
}

fn cursor(file: &File) -> Option<u64> {
    let mut number = [0; 8];
    let mut complement = [0; 8];
    file.read_exact_at(&mut number, 0).ok()?;
    file.read_exact_at(&mut complement, 8).ok()?;
    let number = u64::from_le_bytes(number);
    (u64::from_le_bytes(complement) == !number).then_some(number)
}

/// The writer publishes the cursor first. A reader can see the new number
/// before its segment exists and can open it again on its next read.
pub(super) fn current(directory: &Path, process: u32) -> Option<u64> {
    cursor(&File::open(writer_path(directory, process)).ok()?)
}

pub(super) fn append(directory: &Path, process: u32, line: &[u8]) -> io::Result<()> {
    let writer = writer_path(directory, process);
    let writers = writer.parent().expect("writer state has a directory");
    fs::create_dir_all(writers)?;
    let head = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&writer)?;
    head.lock()?;
    // Only writers use the cursor lock. Readers observe complete lines.
    let previous = cursor(&head);
    let mut cursor_file_exists = false;
    if let Some(number) = previous {
        match OpenOptions::new()
            .read(true)
            .append(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path(directory, process, number))
        {
            Ok(mut file) => {
                cursor_file_exists = true;
                let length = file.metadata()?.len();
                if length > 0 && length.saturating_add(line.len() as u64) <= SEGMENT_BYTES {
                    let mut end = [0];
                    file.read_exact_at(&mut end, length - 1)?;
                    if end[0] == b'\n' {
                        file.write_all(line)?;
                        return file.sync_data();
                    }
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }

    // If the cursor was lost, find the last published name. Never rename or
    // append to a recovered segment, and never reuse its source identity.
    let latest = if cursor_file_exists {
        previous
    } else {
        let retained = segments(directory, process)?;
        previous.max(retained.last().copied())
    };
    let mut number = latest.map_or(Ok(0), next)?;
    loop {
        // Sync the new cursor before publishing its file. A crash in between
        // leaves a harmless gap in the sequence.
        let mut state = [0; 16];
        state[..8].copy_from_slice(&number.to_le_bytes());
        state[8..].copy_from_slice(&(!number).to_le_bytes());
        head.write_all_at(&state, 0)?;
        head.set_len(state.len() as u64)?;
        head.sync_data()?;
        File::open(writers)?.sync_all()?;
        match polylogue_sources::atomic_write::write_atomic_if_absent(
            &path(directory, process, number),
            line,
        ) {
            Ok(()) => break,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => number = next(number)?,
            Err(error) => return Err(error),
        }
    }
    if let Some(parent) = directory
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
    {
        File::open(parent)?.sync_all()?;
    }
    Ok(())
}

fn next(number: u64) -> io::Result<u64> {
    number
        .checked_add(1)
        .ok_or_else(|| io::Error::other("hook spool sequence exhausted"))
}
