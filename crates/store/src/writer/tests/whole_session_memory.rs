//! A session composed whole is read statement by statement and composed a
//! page of events at a time (docs/architecture.md, memory is bounded by
//! streaming): what a re-parse that changes one event of a long session
//! holds grows with the IDs of its events, never with all their
//! statements at once.
use super::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

/// Counts the bytes the process holds live and the most it has held since
/// the last reset. The writer composes on its own thread, so the figure is
/// the process's: a test runs alone in its process.
struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);

fn add(bytes: isize) {
    let now = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(now, Ordering::Relaxed);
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

/// Peak live bytes while `work` runs, above what was live when it started.
fn peak_growth(work: impl FnOnce()) -> isize {
    let start = LIVE.load(Ordering::Relaxed);
    PEAK.store(start, Ordering::Relaxed);
    work();
    PEAK.load(Ordering::Relaxed) - start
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
    peak_growth(|| {
        w.store_reading(reading, None).unwrap();
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    })
}

#[test]
fn a_reparse_that_changes_one_event_composes_the_session_a_page_at_a_time() {
    let w = test_archive();
    let record = vec![b'r'; EVENTS];
    let stored = w.store_reading(reading("first"), Some(&record)).unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());

    // A replacement that states the same composes nothing: what it holds
    // is its reading's rows. One that changes the last event composes the
    // session whole.
    let same = replacing(&w, stored.chain, reading("first"));
    let changed = replacing(&w, stored.chain, reading("changed"));

    assert_eq!(
        count(&w, "SELECT count(*) AS n FROM event"),
        Json::from(EVENTS)
    );
    assert_eq!(
        count(&w, "SELECT count(*) AS n FROM event WHERE kind='changed'"),
        Json::from(1)
    );
    assert_eq!(
        count(&w, "SELECT count(*) AS n FROM event_other_parse"),
        Json::from(0)
    );
    // The composition holds each event's ID and the statements of one
    // page, which stay within what the reading's rows held: holding every
    // statement of the session at once took about 580 bytes an event more.
    let composition = (changed - same) / EVENTS as isize;
    assert!(
        composition < 200,
        "composing the session whole held {composition} bytes an event"
    );
}
