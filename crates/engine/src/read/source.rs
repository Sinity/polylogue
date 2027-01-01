//! One version of a source file, held while its bytes are compared with
//! the archive and stored: a checked suffix, a private clone, or the open file whose
//! facts are checked after every read.

use super::{File, FileFacts, check_source, open_source};
use std::io::{self, BufRead, BufReader, Read};
use std::os::unix::fs::FileExt as _;
use std::path::{Path, PathBuf};

enum Sample {
    Live(File, FileFacts),
    Clone(File),
    End { from: u64, bytes: Vec<u8> },
}

pub(crate) struct Source {
    sample: Sample,
    path: PathBuf,
    /// How many of its bytes are read: the file may have grown past them.
    pub(crate) length: u64,
    compressed: bool,
}

impl Source {
    /// Opens the file found with the facts `expected`. One that has grown
    /// since is read up to its expected end, once its bytes are compared
    /// afresh; any other change is a changed source. A compressed file is
    /// read as found or not at all: its earlier end can cut a frame.
    /// `clone_in` names a directory to clone the bytes into, where the file
    /// system can share them.
    pub(crate) fn open(
        path: &Path,
        expected: FileFacts,
        compressed: bool,
        clone_in: Option<&Path>,
    ) -> io::Result<Self> {
        let file = open_source(path)?;
        let metadata = file.metadata()?;
        let facts = FileFacts::of(&metadata);
        let grown = !compressed
            && (facts.device, facts.inode) == (expected.device, expected.inode)
            && facts.size > expected.size;
        if facts != expected && !grown {
            return Err(super::source_changed("source file changed before reading"));
        }
        let clone = clone_in
            .filter(|_| !compressed)
            .and_then(|directory| reflink(&file, directory, expected.size));
        if clone.is_some() {
            // Bytes added meanwhile are past the clone's end. The path must
            // still name the file that was cloned.
            let at_path = open_source(path)?.metadata()?;
            let at_path = FileFacts::of(&at_path);
            if (at_path.device, at_path.inode) != (facts.device, facts.inode) {
                return Err(super::source_changed("source file replaced before reading"));
            }
        }
        Ok(Self {
            sample: match clone {
                Some(copy) => Sample::Clone(copy),
                None => Sample::Live(file, facts),
            },
            path: path.to_path_buf(),
            length: expected.size,
            compressed,
        })
    }

    /// Fails when the file is no longer the version that was opened: what
    /// was read of it since says nothing.
    pub(crate) fn check(&self) -> io::Result<()> {
        match &self.sample {
            Sample::Live(file, facts) => check_source(file, &self.path, *facts),
            Sample::End { .. } | Sample::Clone(_) => Ok(()),
        }
    }

    /// Finish reading a provisional append while the header's facts still
    /// hold. Any need for earlier bytes must reopen and compare afresh.
    pub(crate) fn keep_append(&mut self, held: u64, needs_line: bool) -> io::Result<()> {
        if !(1..=65536).contains(&self.length.saturating_sub(held)) {
            return Ok(());
        }
        let from = held.saturating_sub(super::OWNED_APPEND_TAIL_BYTES);
        let bytes = self.range(from, self.length)?;
        // Reference capture can need the start of an unfinished record.
        // Leave that unbounded read on the ordinary checked file.
        if needs_line && !bytes[..(held - from) as usize].contains(&b'\n') {
            return Ok(());
        }
        self.sample = Sample::End { from, bytes };
        Ok(())
    }

    pub(crate) fn needs_whole_file(&self) -> io::Result<()> {
        if matches!(self.sample, Sample::End { .. }) {
            return Err(super::source_changed("the comparison needs the whole file"));
        }
        Ok(())
    }

    /// The file's own bytes from `from` on.
    pub(crate) fn bytes(&self, from: u64) -> impl Read + '_ {
        Bytes {
            sample: &self.sample,
            at: from,
            end: self.length,
        }
    }

    /// The bytes the archive stores of it, from the start: a compressed
    /// file's are decoded.
    pub(crate) fn stream(&self) -> io::Result<Box<dyn BufRead + '_>> {
        let bytes = self.bytes(0);
        Ok(if self.compressed {
            Box::new(BufReader::new(zstd::stream::read::Decoder::new(bytes)?))
        } else {
            Box::new(BufReader::with_capacity(1 << 16, bytes))
        })
    }

    /// Where the bytes after the last newline before `end` start, and how
    /// many bytes were read to find it.
    pub(crate) fn after_last_newline(&self, end: u64) -> io::Result<(u64, u64)> {
        let mut at = end;
        while at > 0 {
            let from = at.saturating_sub(1 << 16);
            let part = self.range(from, at)?;
            if let Some(last) = part.iter().rposition(|&byte| byte == b'\n') {
                return Ok((from + last as u64 + 1, end - from));
            }
            at = from;
        }
        Ok((0, end))
    }

    /// One range of the file's bytes, read from the version opened.
    pub(crate) fn range(&self, from: u64, end: u64) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0; (end - from) as usize];
        let read = super::read_exact_checked(&mut self.bytes(from), &mut bytes);
        polylogue_store::fault::check("read.source_range", &self.path.to_string_lossy())
            .map_err(io::Error::other)?;
        self.check()?;
        read?;
        Ok(bytes)
    }
}

/// Reads by position, so readers of one file do not move each other.
struct Bytes<'a> {
    sample: &'a Sample,
    at: u64,
    end: u64,
}

impl Read for Bytes<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let most = (self.end.saturating_sub(self.at)).min(out.len() as u64) as usize;
        let out = &mut out[..most];
        let read = match self.sample {
            Sample::Live(file, _) | Sample::Clone(file) => file.read_at(out, self.at)?,
            Sample::End { from, bytes } => {
                let offset = self.at.checked_sub(*from).ok_or_else(|| {
                    super::source_changed("the comparison needs an earlier part of the file")
                })?;
                bytes.get(offset as usize..).unwrap_or_default().read(out)?
            }
        };
        self.at += read as u64;
        Ok(read)
    }
}

#[cfg(target_os = "linux")]
fn reflink(source: &File, staging: &Path, through: u64) -> Option<File> {
    if through == 0 {
        return None;
    }
    let clone = tempfile::tempfile_in(staging).ok()?;
    if let Err(error) = rustix::fs::ioctl_ficlone(&clone, source) {
        use rustix::fs::{IFlags, ioctl_getflags, ioctl_setflags};
        if error != rustix::io::Errno::INVAL {
            return None;
        }
        // Btrfs reflinks require matching copy-on-write flags. The archive
        // staging file normally inherits NOCOW, unlike the provider's file.
        let mut flags = ioctl_getflags(&clone).ok()?;
        let nocow = ioctl_getflags(source).ok()?.contains(IFlags::NOCOW);
        if flags.contains(IFlags::NOCOW) == nocow {
            return None;
        }
        flags.set(IFlags::NOCOW, nocow);
        ioctl_setflags(&clone, flags).ok()?;
        rustix::fs::ioctl_ficlone(&clone, source).ok()?;
    }
    if clone.metadata().ok()?.len() < through {
        return None;
    }
    // Keep only the compared sample. The clone shares the source's blocks
    // until either file writes them.
    clone.set_len(through).ok()?;
    Some(clone)
}

#[cfg(not(target_os = "linux"))]
fn reflink(_: &File, _: &Path, _: u64) -> Option<File> {
    None
}
