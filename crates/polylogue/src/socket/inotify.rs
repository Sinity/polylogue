//! Linux notifications for socket publication and archive lock release.
use rustix::fs::inotify;
use std::ffi::OsString;
use std::io;
use std::mem::MaybeUninit;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

pub(crate) struct Events {
    descriptor: OwnedFd,
    name: OsString,
}

impl Events {
    pub(super) fn new(path: &Path) -> io::Result<Self> {
        let name = path
            .file_name()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "socket has no file name"))?
            .to_os_string();
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let descriptor =
            inotify::init(inotify::CreateFlags::CLOEXEC | inotify::CreateFlags::NONBLOCK)?;
        inotify::add_watch(
            &descriptor,
            parent,
            inotify::WatchFlags::CREATE
                | inotify::WatchFlags::MOVED_TO
                | inotify::WatchFlags::CLOSE_WRITE
                | inotify::WatchFlags::DELETE_SELF
                | inotify::WatchFlags::MOVE_SELF
                | inotify::WatchFlags::ONLYDIR,
        )?;
        Ok(Self { descriptor, name })
    }

    /// Also watches the archive lock in `home`: its closing by the daemon
    /// that held it wakes a client whose daemon failed before it could
    /// publish its socket.
    pub(super) fn add_lock(&self, home: &Path) -> io::Result<()> {
        // Added to the socket directory's mask when the lock is in it.
        inotify::add_watch(
            &self.descriptor,
            home,
            inotify::WatchFlags::CLOSE_WRITE
                | inotify::WatchFlags::ONLYDIR
                | inotify::WatchFlags::MASK_ADD,
        )?;
        Ok(())
    }

    /// Drain notifications. Closing the writable archive lock also wakes a
    /// client whose daemon failed before it could publish a socket.
    pub(super) fn changed(&self) -> io::Result<bool> {
        let mut bytes = [MaybeUninit::uninit(); 4096];
        let mut reader = inotify::Reader::new(&self.descriptor, &mut bytes);
        let mut changed = false;
        loop {
            let event = match reader.next() {
                Ok(event) => event,
                Err(rustix::io::Errno::AGAIN) => return Ok(changed),
                Err(rustix::io::Errno::INTR) => continue,
                Err(error) => return Err(error.into()),
            };
            if event.events().intersects(
                inotify::ReadFlags::DELETE_SELF
                    | inotify::ReadFlags::MOVE_SELF
                    | inotify::ReadFlags::IGNORED,
            ) {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "the socket directory disappeared while waiting",
                ));
            }
            let name = event.file_name().map(|name| name.to_bytes());
            changed |= name == Some(self.name.as_bytes())
                || (name == Some(b"lock")
                    && event.events().contains(inotify::ReadFlags::CLOSE_WRITE))
                || event.events().contains(inotify::ReadFlags::QUEUE_OVERFLOW);
        }
    }
}

impl AsFd for Events {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.descriptor.as_fd()
    }
}
