//! What an operation did on the thread that ran it. Work it hands to other
//! threads is not counted here; such an operation counts it itself.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

thread_local! {
    /// Every byte asked for so far.
    static ALLOCATED: Cell<u64> = const { Cell::new(0) };
    /// What is held now, and the most held since [`peak`] last began.
    static HELD: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

/// The system's allocator, counting the bytes each thread asks for. A test
/// binary names it: `#[global_allocator] static COUNTED: Allocations =
/// Allocations;`.
#[derive(Debug)]
pub struct Allocations;

/// Counts one change of what is held. A thread that is ending still
/// allocates and has no counters any more.
fn changed(freed: usize, taken: usize) {
    let more = taken.saturating_sub(freed) as u64;
    ALLOCATED
        .try_with(|count| count.set(count.get() + more))
        .ok();
    HELD.try_with(|held| {
        let now = held.get() + taken as isize - freed as isize;
        held.set(now);
        PEAK.try_with(|peak| peak.set(peak.get().max(now))).ok();
    })
    .ok();
}

// SAFETY: every call goes to the system's allocator unchanged.
#[allow(unsafe_code, reason = "an allocator is implemented by unsafe methods")]
unsafe impl GlobalAlloc for Allocations {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's own promises about `layout`.
        let at = unsafe { System.alloc(layout) };
        if !at.is_null() {
            changed(0, layout.size());
        }
        at
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's own promises about `layout`.
        let at = unsafe { System.alloc_zeroed(layout) };
        if !at.is_null() {
            changed(0, layout.size());
        }
        at
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        // SAFETY: the caller's own promises about `at` and `layout`.
        unsafe { System.dealloc(at, layout) };
        changed(layout.size(), 0);
    }
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller's own promises about its arguments.
        let moved = unsafe { System.realloc(at, layout, size) };
        if !moved.is_null() {
            changed(layout.size(), size);
        }
        moved
    }
}

/// The bytes this thread holds, less what other threads freed for it.
pub fn held() -> isize {
    HELD.get()
}

/// Runs `operation` and tells the most this thread held during it, above
/// what it held before.
pub fn peak<T>(operation: impl FnOnce() -> T) -> (T, u64) {
    let before = HELD.get();
    PEAK.set(before);
    let value = operation();
    (value, (PEAK.get() - before) as u64)
}

/// What one operation took.
#[derive(Debug, Clone, Copy)]
pub struct Counted {
    pub seconds: f64,
    /// None where the host does not let a process count its own.
    pub instructions: Option<u64>,
    /// None in a binary without [`Allocations`].
    pub allocated_bytes: Option<u64>,
}

/// Whether this host counts a process's own instructions.
pub fn counts_instructions() -> bool {
    let (_, counted) = count(|| std::hint::black_box((0..1_000_u64).sum::<u64>()));
    counted.instructions.is_some_and(|count| count > 0)
}

/// Runs `operation` and counts what this thread did for it.
pub fn count<T>(operation: impl FnOnce() -> T) -> (T, Counted) {
    let counts_allocations = {
        let before = ALLOCATED.get();
        drop(std::hint::black_box(Box::new(0_u8)));
        ALLOCATED.get() != before
    };
    let counter = Instructions::open();
    let allocated = ALLOCATED.get();
    let first = counter.as_ref().and_then(Instructions::read);
    let began = Instant::now();
    let value = operation();
    let seconds = began.elapsed().as_secs_f64();
    let last = counter.as_ref().and_then(Instructions::read);
    let counted = Counted {
        seconds,
        instructions: first.zip(last).map(|(first, last)| last - first),
        allocated_bytes: counts_allocations.then(|| ALLOCATED.get() - allocated),
    };
    (value, counted)
}

/// The processor's counts of this thread's user instructions: one for each
/// kind of core it has, since each counts only what ran on its own.
struct Instructions(Vec<std::fs::File>);

impl Instructions {
    #[cfg(target_os = "linux")]
    fn open() -> Option<Self> {
        /// The kinds of core, where a processor has several; otherwise the
        /// kernel's own name for its one counter serves.
        const KINDS: &[&str] = &["cpu_core", "cpu_atom"];
        let kinds: Vec<u64> = KINDS
            .iter()
            .filter_map(|kind| {
                let path = format!("/sys/bus/event_source/devices/{kind}/type");
                std::fs::read_to_string(path).ok()?.trim().parse().ok()
            })
            .collect();
        let kinds = if kinds.is_empty() { vec![0] } else { kinds };
        kinds
            .into_iter()
            .map(count_instructions)
            .collect::<Option<_>>()
            .map(Self)
    }

    #[cfg(not(target_os = "linux"))]
    fn open() -> Option<Self> {
        None
    }

    fn read(&self) -> Option<u64> {
        use std::io::Read as _;
        self.0
            .iter()
            .map(|mut counter| {
                let mut count = [0; 8];
                counter.read_exact(&mut count).ok()?;
                Some(u64::from_ne_bytes(count))
            })
            .sum()
    }
}

/// Counts this thread's user instructions on cores of the kind `kind`, the
/// kernel's number for it, or on any core for 0.
#[cfg(target_os = "linux")]
#[allow(unsafe_code, reason = "std does not open performance counters")]
fn count_instructions(kind: u64) -> Option<std::fs::File> {
    use std::os::fd::FromRawFd as _;
    // `perf_event_attr` up to its first published size.
    const SIZE: u32 = 64;
    const HARDWARE: u32 = 0;
    const COUNT_INSTRUCTIONS: u64 = 1;
    // PERF_FLAG_FD_CLOEXEC
    const CLOSE_ON_EXEC: libc::c_ulong = 1 << 3;
    // exclude_kernel | exclude_hv
    const USER_ONLY: u64 = 1 << 5 | 1 << 6;
    #[repr(C)]
    struct Attributes {
        kind: u32,
        size: u32,
        config: u64,
        sample_period: u64,
        sample_type: u64,
        read_format: u64,
        flags: u64,
        rest: [u64; 2],
    }
    const { assert!(size_of::<Attributes>() == SIZE as usize) };
    let attributes = Attributes {
        kind: HARDWARE,
        size: SIZE,
        config: kind << 32 | COUNT_INSTRUCTIONS,
        sample_period: 0,
        sample_type: 0,
        read_format: 0,
        flags: USER_ONLY,
        rest: [0; 2],
    };
    // SAFETY: the kernel reads `attributes` and returns a descriptor, which
    // the file then owns, or an error.
    unsafe {
        let fd = libc::syscall(
            libc::SYS_perf_event_open,
            &raw const attributes,
            0,
            -1,
            -1,
            CLOSE_ON_EXEC,
        );
        (fd >= 0).then(|| std::fs::File::from_raw_fd(fd as i32))
    }
}
