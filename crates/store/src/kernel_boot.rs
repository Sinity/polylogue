use std::io;

/// The kernel's identity for this boot, shared by all processes on the host.
pub fn kernel_boot_id() -> io::Result<String> {
    let value = read_boot_id()?;
    let id = value.trim();
    let uuid = uuid::Uuid::parse_str(id)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    if uuid.is_nil() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the kernel returned a nil boot UUID",
        ));
    }
    Ok(id.to_owned())
}

#[cfg(target_os = "linux")]
fn read_boot_id() -> io::Result<String> {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
}

#[cfg(target_os = "macos")]
fn read_boot_id() -> io::Result<String> {
    // XNU exports a UUID string (36 characters and its NUL terminator).
    let mut bytes = [0u8; 37];
    let mut len = bytes.len();
    // SAFETY: the output and size pointers describe the stack buffer, and
    // the null input pointer with length zero requests a read.
    #[allow(unsafe_code)]
    let result = unsafe {
        libc::sysctlbyname(
            c"kern.bootsessionuuid".as_ptr(),
            bytes.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if result == -1 {
        return Err(io::Error::last_os_error());
    }
    let value = bytes
        .get(..len)
        .and_then(|bytes| std::ffi::CStr::from_bytes_with_nul(bytes).ok())
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid kernel boot UUID"))?;
    Ok(value.to_owned())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn read_boot_id() -> io::Result<String> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "kernel boot identity is unavailable on this platform",
    ))
}
