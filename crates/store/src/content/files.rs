//! Compressed groups are immutable extents. Independent append workers own
//! the writes for their files. SQLite publishes their addresses only after
//! the workers finish writing and syncing the extents the transaction used.

use crate::index::file::with_suffix;
use crate::{Result, StoreError};
use polylogue_model::LockExt as _;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::FileExt as _;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

pub(crate) const STREAMS: usize = 8;
const QUEUED: usize = 4;

pub(crate) fn path(index: &Path, stream: usize) -> PathBuf {
    if stream == 0 {
        with_suffix(index, "-content")
    } else {
        with_suffix(index, &format!("-content.{stream}"))
    }
}

/// Nonnegative addresses name stream zero. The other streams share the
/// negative addresses, interleaved so each stream can grow independently.
#[derive(Clone, Copy)]
struct Address {
    stream: usize,
    offset: u64,
}

impl Address {
    fn encode(self) -> Result<i64> {
        let n = if self.stream == 0 {
            self.offset
        } else {
            let others = STREAMS as u64 - 1;
            self.offset
                .checked_mul(others)
                .and_then(|at| at.checked_add(self.stream as u64 - 1))
                .ok_or_else(out_of_range)?
        };
        let n = i64::try_from(n).map_err(|_| out_of_range())?;
        Ok(if self.stream == 0 { n } else { !n })
    }

    fn decode(at: i64) -> Self {
        if at >= 0 {
            return Self {
                stream: 0,
                offset: at as u64,
            };
        }
        let n = (!at) as u64;
        let others = STREAMS as u64 - 1;
        Self {
            stream: (n % others) as usize + 1,
            offset: n / others,
        }
    }
}

fn out_of_range() -> StoreError {
    StoreError::internal("a content group's place is outside the stored address range")
}

/// A connection pins the files under the same lock that starts its SQL
/// snapshot. Keeps the old inode while that snapshot can name its extents.
pub(super) struct ReadFiles {
    index: Option<PathBuf>,
    files: Mutex<[Option<File>; STREAMS]>,
}

impl ReadFiles {
    pub(super) fn new(index: Option<PathBuf>) -> Self {
        Self {
            index,
            files: Mutex::default(),
        }
    }

    pub(super) fn pin(&self) -> io::Result<()> {
        if let Some(index) = &self.index {
            for (stream, open) in self.files.locked().iter_mut().enumerate() {
                if open.is_none() {
                    match File::open(path(index, stream)) {
                        Ok(file) => *open = Some(file),
                        Err(error) if error.kind() == io::ErrorKind::NotFound => (),
                        Err(error) => return Err(error),
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn read(&self, at: i64, length: i64) -> Result<Vec<u8>> {
        let missing = || StoreError::stored(0, "a content group's bytes are not in its file");
        let index = self.index.as_ref().ok_or_else(missing)?;
        let Address { stream, offset } = Address::decode(at);
        let mut body = vec![0; usize::try_from(length).map_err(|_| missing())?];
        let mut files = self.files.locked();
        let file = match &mut files[stream] {
            Some(file) => file,
            empty => empty.insert(File::open(path(index, stream))?),
        };
        file.read_exact_at(&mut body, offset)?;
        Ok(body)
    }
}

/// The writes of one SQLite write connection, owned by its thread.
pub(super) struct Writes {
    index: PathBuf,
    files: [Option<Stream>; STREAMS],
    workers: Vec<Option<Worker>>,
    directory_needs_sync: bool,
}

struct Stream {
    file: Arc<File>,
    next: u64,
    /// All writes below this offset have finished, so this connection can
    /// read them without waiting for the worker.
    written: u64,
    /// Holds the append lock while this connection has queued extents.
    dirty: bool,
}

impl Writes {
    pub(super) fn new(index: PathBuf, workers: usize) -> Self {
        Self {
            index,
            files: Default::default(),
            workers: (0..workers.clamp(1, STREAMS)).map(|_| None).collect(),
            directory_needs_sync: false,
        }
    }

    pub(super) fn put(&mut self, first_hash_byte: u8, body: &[u8]) -> Result<i64> {
        let lane = first_hash_byte as usize % STREAMS;
        let stream = match &mut self.files[lane] {
            Some(stream) => stream,
            empty => {
                let path = path(&self.index, lane);
                let file = Arc::new(
                    OpenOptions::new()
                        .read(true)
                        .write(true)
                        .create(true)
                        .truncate(false)
                        .open(&path)?,
                );
                self.directory_needs_sync = true;
                empty.insert(Stream {
                    file,
                    next: 0,
                    written: 0,
                    dirty: false,
                })
            }
        };
        if !stream.dirty {
            // Another connection may have used this stream while ours had
            // no open writes. Its file lock holds through the last pwrite,
            // even if its SQL transaction has already rolled back.
            stream.file.lock()?;
            stream.dirty = true;
            stream.next = stream.file.metadata()?.len();
            stream.written = stream.next;
        }
        let at = Address {
            stream: lane,
            offset: stream.next,
        };
        let address = at.encode()?;
        let next = stream
            .next
            .checked_add(body.len() as u64)
            .ok_or_else(out_of_range)?;
        let worker = lane % self.workers.len();
        let worker = match &mut self.workers[worker] {
            Some(worker) => worker,
            empty => empty.insert(Worker::start(worker)?),
        };
        worker.send(Work::Put(
            Arc::clone(&stream.file),
            at.offset,
            body.to_vec(),
        ))?;
        stream.next = next;
        // An unusually large compressed group takes the queue by itself.
        // Reclaim the copy given to the worker before accepting another.
        if body.len() > super::GROUP_BYTES {
            worker.wait()?;
            stream.written = stream.next;
        }
        Ok(address)
    }

    /// The index writer can compose rows from content it has just placed,
    /// before that content is visible to any other connection.
    pub(super) fn wait_readable(&mut self, at: i64) -> io::Result<()> {
        let Address { stream, offset } = Address::decode(at);
        if let Some(file) = &mut self.files[stream]
            && file.dirty
            && offset >= file.written
        {
            let worker = stream % self.workers.len();
            if let Some(worker) = &self.workers[worker] {
                worker.wait()?;
                file.written = file.next;
            }
        }
        Ok(())
    }

    /// Waits for the prepared extents to reach durable storage. Starts all
    /// the file syncs before waiting for any of them.
    pub(super) fn sync(&mut self) -> io::Result<()> {
        self.finish(true)
    }

    pub(super) fn discard(&mut self) -> io::Result<()> {
        self.finish(false)
    }

    fn finish(&mut self, durable: bool) -> io::Result<()> {
        let touched = self.files.iter().flatten().any(|stream| stream.dirty);
        if !touched && !(durable && self.directory_needs_sync) {
            return Ok(());
        }
        let mut files = vec![Vec::new(); self.workers.len()];
        for (lane, stream) in self.files.iter().enumerate() {
            if let Some(stream) = stream
                && stream.dirty
            {
                files[lane % self.workers.len()].push(Arc::clone(&stream.file));
            }
        }
        let mut replies = Vec::new();
        let mut result = Ok(());
        for (worker, files) in self.workers.iter().zip(files) {
            if !files.is_empty()
                && let Some(worker) = worker
            {
                let (reply, received) = sync_channel(1);
                match worker.send(Work::Finish {
                    files,
                    durable,
                    reply,
                }) {
                    Ok(()) => replies.push(received),
                    Err(error) => result = Err(error),
                }
            }
        }
        for reply in replies {
            if let Err(error) = reply.recv().map_err(worker_gone).and_then(|result| result) {
                result = Err(error);
            }
        }
        for stream in self
            .files
            .iter_mut()
            .flatten()
            .filter(|stream| stream.dirty)
        {
            if let Err(error) = stream.file.unlock() {
                result = Err(error);
            }
            stream.dirty = false;
            stream.written = stream.next;
        }
        result?;
        if durable
            && self.directory_needs_sync
            && let Some(dir) = self.index.parent()
        {
            File::open(dir)?.sync_all()?;
            self.directory_needs_sync = false;
        }
        if durable && touched {
            crate::fault::check("content.before_publish", &self.index.to_string_lossy())
                .map_err(io::Error::other)?;
        }
        Ok(())
    }
}

enum Work {
    Put(Arc<File>, u64, Vec<u8>),
    Wait(SyncSender<io::Result<()>>),
    Finish {
        files: Vec<Arc<File>>,
        durable: bool,
        reply: SyncSender<io::Result<()>>,
    },
}

struct Worker {
    send: Option<SyncSender<Work>>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    fn start(worker: usize) -> io::Result<Self> {
        let (send, receive) = sync_channel(QUEUED);
        let thread =
            polylogue_model::spawn_named(format!("polylogue-content-{worker}"), || run(receive))?;
        Ok(Self {
            send: Some(send),
            thread: Some(thread),
        })
    }

    fn send(&self, work: Work) -> io::Result<()> {
        self.send
            .as_ref()
            .expect("the worker has a sender")
            .send(work)
            .map_err(worker_gone)
    }

    fn wait(&self) -> io::Result<()> {
        let (reply, received) = sync_channel(1);
        self.send(Work::Wait(reply))?;
        received.recv().map_err(worker_gone)?
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.send.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn run(receive: Receiver<Work>) {
    let mut failed = None;
    for work in receive {
        match work {
            Work::Put(file, offset, body) => {
                let _doing = crate::activity::doing("writing index content");
                if let Err(error) = file.write_all_at(&body, offset) {
                    failed = Some(error);
                }
            }
            Work::Wait(reply) => {
                let result = failed
                    .as_ref()
                    .map_or(Ok(()), |error| Err(io::Error::other(error.to_string())));
                let _ = reply.send(result);
            }
            Work::Finish {
                files,
                durable,
                reply,
            } => {
                if durable {
                    let _doing = crate::activity::doing("syncing index content");
                    for file in files {
                        if let Err(error) = file.sync_data() {
                            failed = Some(error);
                        }
                    }
                }
                let _ = reply.send(failed.take().map_or(Ok(()), Err));
            }
        }
    }
}

fn worker_gone(_: impl std::fmt::Debug) -> io::Error {
    io::Error::other("the content writer stopped")
}
