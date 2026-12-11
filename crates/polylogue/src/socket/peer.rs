//! Credentials attached by the kernel to the Unix connection.
use std::io;
use std::os::unix::net::UnixStream;

pub(crate) struct Credentials {
    pub(crate) pid: u32,
    pub(crate) uid: u32,
}

#[cfg(target_os = "linux")]
pub(crate) fn credentials(stream: &UnixStream) -> io::Result<Credentials> {
    let peer = rustix::net::sockopt::socket_peercred(stream)?;
    let pid = u32::try_from(peer.pid.as_raw_pid()).map_err(io::Error::other)?;
    Ok(Credentials {
        pid,
        uid: peer.uid.as_raw(),
    })
}

#[cfg(target_os = "macos")]
pub(crate) fn credentials(stream: &UnixStream) -> io::Result<Credentials> {
    use std::os::fd::AsRawFd as _;
    let fd = stream.as_raw_fd();
    let mut uid = 0;
    let mut gid = 0;
    // SAFETY: the stream keeps fd open and both output pointers are valid.
    #[allow(unsafe_code)]
    if unsafe { libc::getpeereid(fd, &mut uid, &mut gid) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let mut pid: libc::pid_t = 0;
    let mut len = std::mem::size_of_val(&pid) as libc::socklen_t;
    // SAFETY: the writable pid buffer matches the documented LOCAL_PEERPID
    // output and len is initialized to its capacity.
    #[allow(unsafe_code)]
    if unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_LOCAL,
            libc::LOCAL_PEERPID,
            (&mut pid as *mut libc::pid_t).cast(),
            &mut len,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    if len as usize != std::mem::size_of_val(&pid) || pid <= 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Unix socket peer process ID",
        ));
    }
    Ok(Credentials {
        pid: pid as u32,
        uid,
    })
}
