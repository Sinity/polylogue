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

/// Connects within `timeout`. A Unix connect to a listener whose accept
/// queue is full waits up to the socket's send timeout, unbounded by
/// default, so the timeout is set before connecting; it stays the stream's
/// send timeout.
pub(crate) fn connect_within(path: &Path, timeout: std::time::Duration) -> io::Result<UnixStream> {
    use rustix::net::{AddressFamily, SocketAddrUnix, SocketType, sockopt};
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
        sockopt::set_socket_timeout(&fd, sockopt::Timeout::Send, Some(timeout))?;
        match rustix::net::connect(&fd, &SocketAddrUnix::new(path)?) {
            Ok(()) => Ok(UnixStream::from(fd)),
            Err(rustix::io::Errno::AGAIN) => Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "{} accepted no connection within {} ms",
                    path.display(),
                    timeout.as_millis()
                ),
            )),
            Err(error) => Err(error.into()),
        }
    })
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
    if result.is_err() {
        let _ = std::fs::remove_file(temporary);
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
        let _ = std::fs::remove_file(&private);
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
