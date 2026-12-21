//! A test VFS over the default Unix one that fails the writes or syncs of
//! one kind of file on the index writer's thread, with the result and the
//! error number the Unix layer leaves for a full disk or a failing device.
//! Each test runs in its own process, so registering it as the default
//! reaches every connection the test opens afterwards; it is never removed.
#![allow(unsafe_code)]
use polylogue_model::LockExt;
use rusqlite::ffi;
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void};
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

/// The kind of file a fault applies to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    /// Statement journals, temporary journals and databases, sorter files.
    Temporary,
    /// A database's write-ahead log.
    Log,
}

/// What fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fails {
    /// Writes, as `SQLITE_FULL` with `ENOSPC` left in `errno`, which is
    /// what the Unix layer returns for a full disk.
    Write,
    /// Syncs, as `SQLITE_IOERR_FSYNC` with `EIO`.
    Sync,
}

struct Methods {
    original: *const ffi::sqlite3_io_methods,
    copied: ffi::sqlite3_io_methods,
    role: Option<Role>,
}

static BASE: AtomicPtr<ffi::sqlite3_vfs> = AtomicPtr::new(ptr::null_mut());
/// Each open file's methods, by the file's address.
static FILES: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());
static FAULT: Mutex<Option<(Role, Fails)>> = Mutex::new(None);
static FIRED: AtomicU32 = AtomicU32::new(0);

/// Makes every connection opened from now on go through this VFS.
pub(super) fn install() {
    // The copied VFS lives for the rest of the process.
    unsafe {
        let base = ffi::sqlite3_vfs_find(ptr::null());
        assert!(!base.is_null());
        BASE.store(base, Ordering::SeqCst);
        let vfs = Box::leak(Box::new(ptr::read(base)));
        vfs.zName = c"polylogue-storage-failure-test".as_ptr();
        vfs.pNext = ptr::null_mut();
        vfs.xOpen = Some(open);
        assert_eq!(ffi::sqlite3_vfs_register(vfs, 1), ffi::SQLITE_OK);
    }
}

/// From now on, fails `fails` on files of `role` on the index writer's thread.
pub(super) fn fail(role: Role, fails: Fails) {
    *FAULT.locked() = Some((role, fails));
}

/// How many operations failed.
pub(super) fn fired() -> u32 {
    FIRED.load(Ordering::SeqCst)
}

fn role(flags: c_int) -> Option<Role> {
    if flags & ffi::SQLITE_OPEN_WAL != 0 {
        Some(Role::Log)
    } else if flags
        & (ffi::SQLITE_OPEN_SUBJOURNAL
            | ffi::SQLITE_OPEN_TEMP_JOURNAL
            | ffi::SQLITE_OPEN_TEMP_DB
            | ffi::SQLITE_OPEN_TRANSIENT_DB)
        != 0
    {
        Some(Role::Temporary)
    } else {
        None
    }
}

/// Whether `fails` fails now on `file`, and with which result and error.
fn fault(file: *mut ffi::sqlite3_file, fails: Fails) -> Option<(c_int, c_int)> {
    let on_writer = std::thread::current().name() == Some(crate::writer::WRITER_THREAD);
    let armed = (*FAULT.locked())?;
    let role = methods(file).role?;
    if !on_writer || armed != (role, fails) {
        return None;
    }
    FIRED.fetch_add(1, Ordering::SeqCst);
    Some(match fails {
        Fails::Write => (ffi::SQLITE_FULL, libc::ENOSPC),
        Fails::Sync => (ffi::SQLITE_IOERR_FSYNC, libc::EIO),
    })
}

fn methods(file: *mut ffi::sqlite3_file) -> &'static Methods {
    let address = FILES.locked()[&(file as usize)];
    // Boxed in `open` and freed only in `close`, after the last call on the file.
    unsafe { &*(address as *const Methods) }
}

fn set_errno(errno: c_int) {
    // The calling thread's own error number.
    unsafe { *libc::__errno_location() = errno };
}

unsafe extern "C" fn open(
    _: *mut ffi::sqlite3_vfs,
    name: *const c_char,
    file: *mut ffi::sqlite3_file,
    flags: c_int,
    out: *mut c_int,
) -> c_int {
    unsafe {
        let base = BASE.load(Ordering::SeqCst);
        let rc = ((*base).xOpen.unwrap())(base, name, file, flags, out);
        if rc != ffi::SQLITE_OK || (*file).pMethods.is_null() {
            return rc;
        }
        let original = (*file).pMethods;
        let mut methods = Box::new(Methods {
            original,
            copied: ptr::read(original),
            role: role(flags),
        });
        methods.copied.xWrite = Some(write);
        methods.copied.xSync = Some(sync);
        methods.copied.xClose = Some(close);
        (*file).pMethods = &methods.copied;
        FILES
            .locked()
            .insert(file as usize, Box::into_raw(methods) as usize);
        rc
    }
}

unsafe extern "C" fn close(file: *mut ffi::sqlite3_file) -> c_int {
    unsafe {
        let address = FILES.locked().remove(&(file as usize)).unwrap();
        let methods = Box::from_raw(address as *mut Methods);
        (*file).pMethods = methods.original;
        ((*methods.original).xClose.unwrap())(file)
    }
}

unsafe extern "C" fn write(
    file: *mut ffi::sqlite3_file,
    buffer: *const c_void,
    amount: c_int,
    offset: ffi::sqlite3_int64,
) -> c_int {
    if let Some((result, errno)) = fault(file, Fails::Write) {
        set_errno(errno);
        return result;
    }
    unsafe { ((*methods(file).original).xWrite.unwrap())(file, buffer, amount, offset) }
}

unsafe extern "C" fn sync(file: *mut ffi::sqlite3_file, flags: c_int) -> c_int {
    if let Some((result, errno)) = fault(file, Fails::Sync) {
        set_errno(errno);
        return result;
    }
    unsafe { ((*methods(file).original).xSync.unwrap())(file, flags) }
}
