//! A session composed whole is read statement by statement and composed a
//! page of events at a time (docs/architecture.md, memory is bounded by
//! streaming): what a re-parse that changes the kind of a long session
//! holds grows with the IDs of its events, never with all their
//! statements at once.
use super::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicIsize, Ordering};

/// Counts the bytes the index writer's thread allocates and frees, and the
/// most it has held since the last reset. Only that thread composes; the
/// other threads of the process (summaries, search, status) run on their
/// own schedule and would make the figure depend on the machine's timing.
struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);
/// The least held since the last reset, and the most held above it.
static LOW: AtomicIsize = AtomicIsize::new(0);
static RISE: AtomicIsize = AtomicIsize::new(0);

thread_local! {
    /// Whether this thread is the index writer's: unknown (0), yes (1), no (2).
    static WRITER: Cell<u8> = const { Cell::new(0) };
    /// Set while this thread's allocation is being counted, so that finding
    /// the thread's name, which may allocate, is not counted or re-entered.
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

fn on_writer() -> bool {
    if COUNTING.with(|counting| counting.replace(true)) {
        return false;
    }
    let writer = WRITER.with(|writer| {
        if writer.get() == 0 {
            let name = std::thread::current().name() == Some(crate::writer::WRITER_THREAD);
            writer.set(if name { 1 } else { 2 });
        }
        writer.get() == 1
    });
    COUNTING.with(|counting| counting.set(false));
    writer
}

fn add(bytes: isize) {
    if !on_writer() {
        return;
    }
    let now = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
    let low = LOW.fetch_min(now, Ordering::Relaxed).min(now);
    RISE.fetch_max(now - low, Ordering::Relaxed);
}

// SAFETY: every call is forwarded to `System`; the counters only observe.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            add(layout.size() as isize);
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        add(-(layout.size() as isize));
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new = unsafe { System.realloc(ptr, layout, new_size) };
        if !new.is_null() {
            add(new_size as isize - layout.size() as isize);
        }
        new
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The most the writer's thread held while `work` ran above the least it
/// had held before that point. Memory the thread allocated earlier and
/// frees during the window (a lookup table merged between batches, a
/// buffer of earlier work) then lowers the floor instead of hiding the
/// window's own growth.
pub(super) fn peak_growth(work: impl FnOnce()) -> isize {
    let start = LIVE.load(Ordering::Relaxed);
    LOW.store(start, Ordering::Relaxed);
    RISE.store(0, Ordering::Relaxed);
    work();
    RISE.load(Ordering::Relaxed)
}

/// Events in the session: several pages of a composition.
const EVENTS: usize = 6_000;

/// A reading of `input` stating `EVENTS` events of session `s`, the last
/// of kind `last`.
fn reading(last: &str) -> Batch {
    let events = (0..EVENTS)
        .map(|i| Event {
            session: Some(sid("s")),
            kind: if i + 1 == EVENTS {
                last.into()
            } else {
                format!("kind-{}", i % 7)
            },
            at: Timestamp::from_unix_ms(1_000 + i as i64),
            at_quality: polylogue_model::TimeQuality::Captured,
            at_precision: None,
            at_until: None,
            after: None,
            range: Some((i as u64, i as u64 + 1)),
            data: serde_json::json!({"n": i, "note": "an event of a long session"}),
        })
        .map(Into::into)
        .collect();
    let mut read = batch("long", Route::Live, 0, Vec::new(), &["s"]);
    read.length = EVENTS as u64;
    let mut step = ParsePart::new(
        Output {
            sessions: vec![Session::new(sid("s"), SessionKind::Main)],
            events,
            ..Output::default()
        },
        counts(0),
        0..EVENTS as u64,
        true,
    );
    step.parse_version = "synthetic=1".into();
    read.parse = vec![step];
    read
}

fn count(w: &TestArchive, sql: &str) -> Json {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader().unwrap().query(sql, &[]).unwrap()[0]["n"].clone()
}

/// The peak growth while `w` replaces the chain with `reading`.
fn replacing(w: &TestArchive, chain: i64, mut reading: Batch) -> isize {
    reading.change = Change::Reparse { chain };
    reading.observation = None;
    for step in &mut reading.parse {
        step.prepare();
    }
    // The work an earlier write left the writer (its summaries' and search
    // entries' writes, which follow its commit) is done before the window,
    // and this replacement's is done inside it, so each window holds the
    // same kind of work whatever the machine's timing.
    assert!(w.writer.flush().unwrap().errors.is_empty());
    peak_growth(|| {
        w.store_reading(reading, None).unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
    })
}

#[test]
fn a_reparse_that_changes_session_kind_composes_events_a_page_at_a_time() {
    let w = test_archive();
    let record = vec![b'r'; EVENTS];
    let stored = w.store_reading(reading("first"), Some(&record)).unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());

    // A replacement that states the same composes nothing: what it holds
    // is its reading's rows. Changing a session fact as well as the last
    // event ensures that the second window includes whole composition.
    let same = replacing(&w, stored.chain, reading("first"));
    let mut other = reading("changed");
    other.parse[0].output.sessions[0].kind = SessionKind::Compaction;
    let before = crate::writer::record::record().sessions_composed_whole;
    let changed = replacing(&w, stored.chain, other);
    assert_eq!(
        crate::writer::record::record().sessions_composed_whole - before,
        1
    );

    assert_eq!(
        count(&w, "SELECT count(*) AS n FROM event"),
        Json::from(EVENTS)
    );
    assert_eq!(
        count(&w, "SELECT count(*) AS n FROM event WHERE kind='changed'"),
        Json::from(1)
    );
    assert_eq!(
        count(
            &w,
            "SELECT count(*) AS n FROM event_parse p
         WHERE NOT EXISTS(SELECT 1 FROM event e WHERE e.statement_pk=p.pk)"
        ),
        Json::from(0)
    );
    // The composition holds each event's ID and the statements of one
    // page, which stay within what the reading's rows held: holding every
    // statement of the session at once took about 580 bytes an event more.
    let composition = (changed - same) / EVENTS as isize;
    assert!(
        composition < 200,
        "composing the session whole held {composition} bytes an event \
         (replacement stating the same: {same} bytes, changing one event: {changed})"
    );
}
