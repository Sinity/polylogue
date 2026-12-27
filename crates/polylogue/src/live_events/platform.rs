use std::os::fd::OwnedFd;

/// The platform's process-start token and whether the process has exited.
#[cfg(target_os = "linux")]
pub(super) fn process_start(pid: u32) -> Option<(u64, bool)> {
    let stat = super::stat(std::path::Path::new("/proc"), pid)?;
    Some((stat.start, stat.zombie))
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub(super) fn process_start(pid: u32) -> Option<(u64, bool)> {
    let native_pid = libc::pid_t::try_from(pid).ok().filter(|&pid| pid > 0)?;
    let mut info = std::mem::MaybeUninit::<libc::proc_bsdinfo>::uninit();
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
    // SAFETY: The output has the size and alignment of one proc_bsdinfo,
    // as required by PROC_PIDTBSDINFO.
    let count = unsafe {
        libc::proc_pidinfo(
            native_pid,
            libc::PROC_PIDTBSDINFO,
            0,
            info.as_mut_ptr().cast(),
            size,
        )
    };
    if count != size {
        return None;
    }
    // SAFETY: An exact-size reply initialized the structure.
    let info = unsafe { info.assume_init() };
    if info.pbi_pid != pid || info.pbi_start_tvsec == 0 || info.pbi_start_tvusec >= 1_000_000 {
        return None;
    }
    let start = info
        .pbi_start_tvsec
        .checked_mul(1_000_000)?
        .checked_add(info.pbi_start_tvusec)?;
    Some((start, info.pbi_status == libc::SZOMB))
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(super) fn process_start(_pid: u32) -> Option<(u64, bool)> {
    None
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub(super) fn root_running(pid: u32, start: u64) -> Option<bool> {
    if let Some((current, zombie)) = process_start(pid) {
        return Some(current == start && !zombie);
    }
    let pid = libc::pid_t::try_from(pid).ok().filter(|&pid| pid > 0)?;
    // SAFETY: A positive pid and signal zero check one process's existence
    // without delivering a signal. Permission errors give no identity evidence.
    if unsafe { libc::kill(pid, 0) } == -1
        && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
    {
        return Some(false);
    }
    None
}

#[cfg(not(target_os = "macos"))]
pub(super) fn root_running(_pid: u32, _start: u64) -> Option<bool> {
    None
}

#[cfg(target_os = "linux")]
pub(crate) fn pidfd(pid: u32) -> Option<OwnedFd> {
    let pid = rustix::process::Pid::from_raw(i32::try_from(pid).ok()?)?;
    rustix::process::pidfd_open(pid, rustix::process::PidfdFlags::empty()).ok()
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn pidfd(_pid: u32) -> Option<OwnedFd> {
    None
}

/// The unit of the processor and start times in `/proc/<pid>/stat`.
pub(super) fn ticks_per_second() -> Option<u64> {
    system_constant(libc::_SC_CLK_TCK)
}

pub(super) fn page_bytes() -> Option<u64> {
    system_constant(libc::_SC_PAGESIZE)
}

#[allow(unsafe_code)]
fn system_constant(name: libc::c_int) -> Option<u64> {
    // SAFETY: sysconf reads a constant.
    let value = unsafe { libc::sysconf(name) };
    u64::try_from(value).ok().filter(|value| *value > 0)
}
