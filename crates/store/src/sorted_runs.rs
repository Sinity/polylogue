//! One external sorter for every sorted stream a build writes: records are
//! (key, value) byte strings, buffered up to a memory budget, sorted by key
//! and spilled as zstd-compressed runs; a k-way merge reads the runs
//! forward in key order. Memory is the budget plus one reader per run
//! merged, whatever the number of records.
use polylogue_model::BlobHash;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

/// The compression window of a run. What a build sorts is mostly values
/// compressed already, so a long window gains little, and a reader's
/// memory is mostly its window.
const WINDOW_LOG: u32 = 17;
/// The read buffer on a run's file: reads of this size keep the merge's
/// reads across many runs sequential enough for a disk.
const FILE_BUFFER: usize = 128 << 10;
/// The buffer records are parsed from.
const RECORD_BUFFER: usize = 16 << 10;
/// What one open run takes: its file buffer, the decoder's window, block
/// and input buffers, and the record buffer.
pub(crate) const RUN_MEMORY: usize = FILE_BUFFER + (1 << WINDOW_LOG) + (384 << 10) + RECORD_BUFFER;

/// Compressed bytes read and written by the private build's sorted streams.
#[derive(Default)]
pub(crate) struct RunIo {
    read: AtomicU64,
    written: AtomicU64,
}

impl RunIo {
    pub(crate) fn snapshot(&self) -> (u64, u64) {
        (
            self.read.load(Ordering::Relaxed),
            self.written.load(Ordering::Relaxed),
        )
    }

    fn wrote(&self, bytes: u64) {
        self.written.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Count at the file buffer, once per refill, rather than per record.
struct RunFile {
    file: File,
    io: Option<Arc<RunIo>>,
}

impl Read for RunFile {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read(bytes)?;
        if let Some(io) = &self.io {
            io.read.fetch_add(n as u64, Ordering::Relaxed);
        }
        Ok(n)
    }
}

pub(crate) fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn read_varint(r: &mut dyn Read) -> io::Result<Option<u64>> {
    let (mut v, mut shift, mut byte) = (0u64, 0, [0u8]);
    loop {
        if r.read(&mut byte)? == 0 {
            return if shift == 0 {
                Ok(None)
            } else {
                Err(io::ErrorKind::UnexpectedEof.into())
            };
        }
        v |= u64::from(byte[0] & 0x7f) << shift;
        if byte[0] < 0x80 {
            return Ok(Some(v));
        }
        shift += 7;
    }
}

/// A sequential, compressed record file.
struct RecordWriter<W: Write>(zstd::stream::write::Encoder<'static, BufWriter<W>>);

impl<W: Write> RecordWriter<W> {
    fn new(output: W) -> io::Result<Self> {
        let file = BufWriter::with_capacity(1 << 20, output);
        let mut encoder = zstd::stream::write::Encoder::new(file, 1)?;
        encoder.window_log(WINDOW_LOG)?;
        Ok(Self(encoder))
    }

    fn record(&mut self, key: &[u8], value: &[u8]) -> io::Result<()> {
        let mut head = Vec::with_capacity(20);
        put_varint(&mut head, key.len() as u64);
        put_varint(&mut head, value.len() as u64);
        self.0.write_all(&head)?;
        self.0.write_all(key)?;
        self.0.write_all(value)
    }

    fn finish(self) -> io::Result<W> {
        let mut output = self.0.finish()?;
        output.flush()?;
        Ok(output.into_parts().0)
    }
}

/// The compressed bytes of a run retained for a later rebuild attempt.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RunChecksum {
    pub(crate) length: u64,
    pub(crate) hash: BlobHash,
}

impl RunChecksum {
    pub(crate) fn matches(
        &self,
        path: &Path,
        stop: &crate::cancellation::Cancellation,
    ) -> crate::Result<bool> {
        let mut file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.len() != self.length {
            return Ok(false);
        }
        let mut buffer = [0; FILE_BUFFER];
        let mut hash = blake3::Hasher::new();
        loop {
            stop.check()?;
            let n = file.read(&mut buffer)?;
            if n == 0 {
                return Ok(hash.finalize().as_bytes() == &self.hash.0);
            }
            hash.update(&buffer[..n]);
        }
    }
}

struct ChecksummedFile {
    file: File,
    hash: blake3::Hasher,
    length: u64,
}

impl Write for ChecksummedFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.file.write(bytes)?;
        self.hash.update(&bytes[..written]);
        self.length += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

/// Reads a record file forward.
pub(crate) struct RecordReader {
    inner: Box<dyn Read + Send>,
    key: Vec<u8>,
    value: Vec<u8>,
}

impl RecordReader {
    fn open_with_io(path: &Path, io: Option<Arc<RunIo>>) -> io::Result<Self> {
        let file = BufReader::with_capacity(
            FILE_BUFFER,
            RunFile {
                file: File::open(path)?,
                io,
            },
        );
        let mut decoder = zstd::stream::read::Decoder::with_buffer(file)?;
        decoder.window_log_max(WINDOW_LOG)?;
        Ok(Self {
            inner: Box::new(BufReader::with_capacity(RECORD_BUFFER, decoder)),
            key: Vec::new(),
            value: Vec::new(),
        })
    }

    /// Reads the next record; false at the end, where the reader lets go of
    /// its file and buffers.
    fn advance(&mut self) -> io::Result<bool> {
        let Some(key) = read_varint(&mut self.inner)? else {
            self.inner = Box::new(io::empty());
            self.key = Vec::new();
            self.value = Vec::new();
            return Ok(false);
        };
        let value = read_varint(&mut self.inner)?.ok_or(io::ErrorKind::UnexpectedEof)?;
        self.key.resize(key as usize, 0);
        self.inner.read_exact(&mut self.key)?;
        self.value.resize(value as usize, 0);
        self.inner.read_exact(&mut self.value)?;
        Ok(true)
    }
}

/// Buffers records up to `budget` bytes, then spills them sorted as a run.
pub(crate) struct Sorter {
    dir: PathBuf,
    name: String,
    budget: usize,
    arena: Vec<u8>,
    /// (offset, key length, value length) of each buffered record.
    index: Vec<(usize, u32, u32)>,
    runs: Vec<PathBuf>,
    checksums: Option<Vec<RunChecksum>>,
    io: Option<Arc<RunIo>>,
}

impl Sorter {
    pub(crate) fn new(dir: &Path, name: String, budget: usize) -> Self {
        Self {
            dir: dir.to_owned(),
            name,
            budget,
            arena: Vec::new(),
            index: Vec::new(),
            runs: Vec::new(),
            checksums: None,
            io: None,
        }
    }

    pub(crate) fn with_checksums(dir: &Path, name: String, budget: usize) -> Self {
        Self {
            checksums: Some(Vec::new()),
            ..Self::new(dir, name, budget)
        }
    }

    pub(crate) fn measuring(mut self, io: Arc<RunIo>) -> Self {
        self.io = Some(io);
        self
    }

    pub(crate) fn push(&mut self, key: &[u8], value: &[u8]) -> io::Result<()> {
        let at = self.arena.len();
        self.arena.extend_from_slice(key);
        self.arena.extend_from_slice(value);
        self.index.push((at, key.len() as u32, value.len() as u32));
        if self.arena.len() + self.index.len() * 16 >= self.budget {
            self.spill()?;
        }
        Ok(())
    }

    fn spill(&mut self) -> io::Result<()> {
        if self.index.is_empty() {
            return Ok(());
        }
        let arena = &self.arena;
        let key = |&(at, k, _): &(usize, u32, u32)| &arena[at..at + k as usize];
        // Stable, so equal keys keep the order they were pushed in.
        self.index.sort_by(|a, b| key(a).cmp(key(b)));
        let path = self
            .dir
            .join(format!("{}-{:05}.run", self.name, self.runs.len()));
        let file = File::create(&path)?;
        if let Some(checksums) = &mut self.checksums {
            let file = write_run(
                ChecksummedFile {
                    file,
                    hash: blake3::Hasher::new(),
                    length: 0,
                },
                arena,
                &self.index,
            )?;
            if let Some(io) = &self.io {
                io.wrote(file.length);
            }
            checksums.push(RunChecksum {
                length: file.length,
                hash: BlobHash(*file.hash.finalize().as_bytes()),
            });
        } else {
            let file = write_run(file, arena, &self.index)?;
            if let Some(io) = &self.io {
                io.wrote(file.metadata()?.len());
            }
        }
        self.runs.push(path);
        self.arena.clear();
        self.index.clear();
        Ok(())
    }

    /// Spills what is buffered and returns the runs, in the order written.
    pub(crate) fn finish(mut self) -> io::Result<Vec<PathBuf>> {
        self.spill()?;
        Ok(self.runs)
    }

    pub(crate) fn finish_with_checksums(mut self) -> io::Result<Vec<(PathBuf, RunChecksum)>> {
        self.spill()?;
        let checksums = self
            .checksums
            .ok_or_else(|| io::Error::other("the sorter did not record checksums"))?;
        debug_assert_eq!(self.runs.len(), checksums.len());
        Ok(self.runs.into_iter().zip(checksums).collect())
    }
}

fn write_run<W: Write>(output: W, arena: &[u8], index: &[(usize, u32, u32)]) -> io::Result<W> {
    let mut writer = RecordWriter::new(output)?;
    for &(at, key, value) in index {
        let (key, value) = (key as usize, value as usize);
        writer.record(&arena[at..at + key], &arena[at + key..at + key + value])?;
    }
    writer.finish()
}

/// K-way merge over sorted runs. Equal keys come out in run order.
pub(crate) struct Merger {
    readers: Vec<RecordReader>,
    heap: Vec<usize>,
    advance_top: bool,
    io: Option<Arc<RunIo>>,
}

impl Merger {
    /// Opens `runs`, read forward in at most `memory` bytes. Runs that fit
    /// are merged as written; past what fits, the fewest leading runs that
    /// bring the rest within it are first merged into one run in `dir`, so
    /// that only those are written again. The runs a merge replaces are
    /// removed.
    #[cfg(test)]
    pub(crate) fn open(runs: Vec<PathBuf>, dir: &Path, memory: usize) -> io::Result<Self> {
        Self::open_with_io(runs, dir, memory, None)
    }

    pub(crate) fn open_with_io(
        mut runs: Vec<PathBuf>,
        dir: &Path,
        memory: usize,
        io: Option<Arc<RunIo>>,
    ) -> io::Result<Self> {
        let fan_in = (memory / RUN_MEMORY).max(2);
        while runs.len() > fan_in {
            let group: Vec<PathBuf> = runs
                .drain(..(runs.len() - fan_in + 1).min(fan_in))
                .collect();
            // Merges of one directory never share a name.
            static MERGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let path = dir.join(format!(
                "merged-{}.run",
                MERGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            let mut merged = Merger::open_with_io(group.clone(), dir, memory, io.clone())?;
            let mut w = RecordWriter::new(File::create(&path)?)?;
            while let Some((k, v)) = merged.next()? {
                w.record(k, v)?;
            }
            let file = w.finish()?;
            if let Some(io) = &io {
                io.wrote(file.metadata()?.len());
            }
            for run in &group {
                std::fs::remove_file(run)?;
            }
            runs.insert(0, path);
        }
        let mut readers = Vec::new();
        for path in &runs {
            let mut r = RecordReader::open_with_io(path, io.clone())?;
            if r.advance()? {
                readers.push(r);
            }
        }
        let mut m = Merger {
            heap: (0..readers.len()).collect(),
            readers,
            advance_top: false,
            io,
        };
        for i in (0..m.heap.len() / 2).rev() {
            m.sift_down(i);
        }
        Ok(m)
    }

    /// Writes the unread suffix as one immutable, synced run.
    pub(crate) fn seal(
        &mut self,
        path: &Path,
        stop: &crate::cancellation::Cancellation,
    ) -> crate::Result<RunChecksum> {
        let mut writer = RecordWriter::new(ChecksummedFile {
            file: File::create(path)?,
            hash: blake3::Hasher::new(),
            length: 0,
        })?;
        while let Some((key, value)) = self.next()? {
            stop.check()?;
            writer.record(key, value)?;
        }
        let ChecksummedFile { file, hash, length } = writer.finish()?;
        if let Some(io) = &self.io {
            io.wrote(length);
        }
        file.sync_all()?;
        Ok(RunChecksum {
            length,
            hash: BlobHash(*hash.finalize().as_bytes()),
        })
    }

    /// What the runs still being read hold.
    pub(crate) fn memory(&self) -> usize {
        self.heap.len() * RUN_MEMORY
    }

    fn less(&self, a: usize, b: usize) -> bool {
        match self.readers[a].key.cmp(&self.readers[b].key) {
            std::cmp::Ordering::Equal => a < b,
            order => order.is_lt(),
        }
    }

    fn sift_down(&mut self, mut i: usize) {
        let n = self.heap.len();
        loop {
            let (l, r) = (2 * i + 1, 2 * i + 2);
            let mut m = i;
            if l < n && self.less(self.heap[l], self.heap[m]) {
                m = l;
            }
            if r < n && self.less(self.heap[r], self.heap[m]) {
                m = r;
            }
            if m == i {
                return;
            }
            self.heap.swap(i, m);
            i = m;
        }
    }

    fn settle(&mut self) -> io::Result<()> {
        if std::mem::take(&mut self.advance_top) {
            let top = self.heap[0];
            if self.readers[top].advance()? {
                self.sift_down(0);
            } else {
                let last = self.heap.pop().expect("a reader on the heap");
                if !self.heap.is_empty() {
                    self.heap[0] = last;
                    self.sift_down(0);
                }
            }
        }
        Ok(())
    }

    /// The record [`Self::next`] returns next, left in place.
    pub(crate) fn peek(&mut self) -> io::Result<Option<(&[u8], &[u8])>> {
        self.settle()?;
        Ok(self.heap.first().map(|&top| {
            let r = &self.readers[top];
            (r.key.as_slice(), r.value.as_slice())
        }))
    }

    /// The next record.
    pub(crate) fn next(&mut self) -> io::Result<Option<(&[u8], &[u8])>> {
        self.settle()?;
        if self.heap.is_empty() {
            return Ok(None);
        }
        self.advance_top = true;
        let r = &self.readers[self.heap[0]];
        Ok(Some((r.key.as_slice(), r.value.as_slice())))
    }
}

#[cfg(test)]
mod tests;
