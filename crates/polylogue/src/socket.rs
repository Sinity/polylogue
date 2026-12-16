//! Publish and connect to local Unix sockets.
use std::io;
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};

/// The longest pathname in a Unix socket address, excluding the NUL.
#[cfg(target_os = "linux")]
const SOCKET_PATH_LIMIT: usize = 107;
#[cfg(target_os = "macos")]
const SOCKET_PATH_LIMIT: usize = 103;

/// On Linux, reach a long pathname through its open parent directory.
fn with_short_path<T>(path: &Path, open: impl FnOnce(&Path) -> io::Result<T>) -> io::Result<T> {
    if path.as_os_str().as_bytes().len() <= SOCKET_PATH_LIMIT {
        return open(path);
    }
    #[cfg(target_os = "linux")]
    {
        let name = path.file_name().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "socket has no file name")
        })?;
        let parent = std::fs::File::open(path.parent().unwrap_or_else(|| Path::new(".")))?;
        let alias = PathBuf::from(format!("/proc/self/fd/{}", parent.as_raw_fd())).join(name);
        open(&alias)
    }
    #[cfg(target_os = "macos")]
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "Unix socket path {} exceeds {SOCKET_PATH_LIMIT} bytes; choose a shorter runtime directory",
            path.display()
        ),
    ))
}

pub(crate) fn connect(path: &Path) -> io::Result<UnixStream> {
    with_short_path(path, |path| UnixStream::connect(path))
}

/// Linux bounds a full Unix accept queue by the send timeout. Darwin
/// also needs a nonblocking connect and a check of the pending error.
pub(crate) fn connect_within(path: &Path, timeout: std::time::Duration) -> io::Result<UnixStream> {
    let until = std::time::Instant::now()
        .checked_add(timeout)
        .ok_or(io::ErrorKind::InvalidInput)?;
    connect_until(path, until)
}

pub(crate) fn connect_until(path: &Path, until: std::time::Instant) -> io::Result<UnixStream> {
    use rustix::net::{AddressFamily, SocketAddrUnix, SocketType, sockopt};
    remaining(until)?;
    with_short_path(path, |path| {
        #[cfg(target_os = "linux")]
        let fd = rustix::net::socket_with(
            AddressFamily::UNIX,
            SocketType::STREAM,
            rustix::net::SocketFlags::CLOEXEC,
            None,
        )?;
        #[cfg(target_os = "macos")]
        let fd = {
            let fd = rustix::net::socket(AddressFamily::UNIX, SocketType::STREAM, None)?;
            rustix::io::fcntl_setfd(&fd, rustix::io::FdFlags::CLOEXEC)?;
            sockopt::set_socket_nosigpipe(&fd, true)?;
            fd
        };
        let socket = UnixStream::from(fd);
        #[cfg(target_os = "macos")]
        socket.set_nonblocking(true)?;
        let timeout = remaining(until)?;
        sockopt::set_socket_timeout(&socket, sockopt::Timeout::Send, Some(timeout))?;
        match rustix::net::connect(&socket, &SocketAddrUnix::new(path)?) {
            Ok(()) => {}
            #[cfg(target_os = "macos")]
            Err(rustix::io::Errno::INPROGRESS) => {
                wait_writable(&socket, until)?;
                if let Some(error) = socket.take_error()? {
                    return Err(error);
                }
            }
            Err(rustix::io::Errno::AGAIN) => {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!(
                        "{} accepted no connection within {} ms",
                        path.display(),
                        timeout.as_millis()
                    ),
                ));
            }
            Err(error) => return Err(error.into()),
        }
        #[cfg(target_os = "macos")]
        socket.set_nonblocking(false)?;
        Ok(socket)
    })
}

fn remaining(until: std::time::Instant) -> io::Result<std::time::Duration> {
    until
        .checked_duration_since(std::time::Instant::now())
        .filter(|left| !left.is_zero())
        .ok_or_else(|| io::ErrorKind::TimedOut.into())
}

fn wait_writable(socket: &UnixStream, until: std::time::Instant) -> io::Result<()> {
    use rustix::event::{PollFd, PollFlags, Timespec, poll};
    loop {
        let timeout = Timespec::try_from(remaining(until)?).map_err(io::Error::other)?;
        match poll(&mut [PollFd::new(socket, PollFlags::OUT)], Some(&timeout)) {
            Ok(0) | Err(rustix::io::Errno::INTR) => continue,
            Ok(_) => return Ok(()),
            Err(error) => return Err(error.into()),
        }
    }
}

/// A trickling peer must not renew the budget on each short write. Use
/// per-send flags so a concurrent reader on a duplicate stays blocking.
pub(crate) fn send_until(
    socket: &UnixStream,
    mut bytes: &[u8],
    until: std::time::Instant,
) -> io::Result<()> {
    use rustix::net::{SendFlags, send};
    let flags = SendFlags::DONTWAIT;
    #[cfg(target_os = "linux")]
    let flags = flags | SendFlags::NOSIGNAL;
    while !bytes.is_empty() {
        remaining(until)?;
        match send(socket, bytes, flags) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => bytes = &bytes[n..],
            Err(rustix::io::Errno::INTR) => continue,
            Err(rustix::io::Errno::AGAIN) => wait_writable(socket, until)?,
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

/// Publishes a managed MCP address after the archive's own listener is ready.
/// The service owns this path for the lifetime of its private runtime directory.
/// Leaving a dangling link during a stop avoids an old instance unlinking
/// its successor's endpoint.
pub(crate) fn publish_mcp_link(path: &Path, target: &Path) -> io::Result<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let directory = path.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "the MCP socket has no parent directory",
        )
    })?;
    let metadata = std::fs::metadata(directory)?;
    if !metadata.is_dir()
        || metadata.permissions().mode() & 0o077 != 0
        || metadata.uid() != rustix::process::geteuid().as_raw()
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "the MCP socket needs a private directory owned by the daemon user",
        ));
    }
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if !metadata.is_symlink() => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "the MCP socket path is not a symlink",
            ));
        }
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let temporary = path.with_file_name(format!(".polylogue-mcp-{}", uuid::Uuid::now_v7()));
    std::os::unix::fs::symlink(target, &temporary)?;
    let result = std::fs::rename(&temporary, path);
    if result.is_err()
        && let Err(error) = std::fs::remove_file(temporary)
    {
        polylogue_store::log!(warning, "could not remove unpublished MCP link: {error}");
    }
    result
}

/// The caller owns the path through its archive lock or hosted-session identity.
/// Publish only after bind has also made the socket listen.
pub(crate) fn bind(path: &Path) -> io::Result<UnixListener> {
    let mut private = path.as_os_str().to_os_string();
    private.push(".binding");
    let private = PathBuf::from(private);
    match std::fs::remove_file(&private) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
        _ => {}
    }
    let listener = with_short_path(&private, |path| UnixListener::bind(path));
    let result = listener.and_then(|listener| {
        std::fs::rename(&private, path)?;
        Ok(listener)
    });
    if result.is_err() {
        // bind can fail before creating the socket. The next bind unlinks any residue.
        std::fs::remove_file(&private).ok();
    }
    result
}

#[cfg(target_os = "linux")]
mod inotify;
mod peer;
pub(crate) use peer::credentials;
mod watch;
pub(crate) use watch::{Wake, Watch};

#[cfg(test)]
mod tests;
