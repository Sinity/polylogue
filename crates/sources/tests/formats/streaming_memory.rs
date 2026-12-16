//! Streaming scans hold one record at a time: the peak heap a scan keeps
//! live on its thread stays near one record, however many records the
//! input has.

use polylogue_sources::export::ExportParser;
use polylogue_sources::openrouter::OpenRouter;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::{Read, Seek, SeekFrom};

/// Counts the bytes each thread holds live and the most it has held since
/// the last reset, so one test's figure is not mixed with other threads'.
struct ThreadCounting;

thread_local! {
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

fn add(bytes: isize) {
    // The allocator still runs after TLS teardown. It must never panic or allocate
    // while looking up counters the finished thread can no longer observe.
    LIVE.try_with(|live| {
        let now = live.get() + bytes;
        live.set(now);
        PEAK.try_with(|peak| peak.set(peak.get().max(now))).ok();
    })
    .ok();
}

// SAFETY: every call is forwarded to `System`; the counters only observe.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for ThreadCounting {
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
static ALLOCATOR: ThreadCounting = ThreadCounting;

/// Peak live bytes on this thread while `work` runs, above what was live
/// when it started.
fn peak_growth(work: impl FnOnce()) -> isize {
    let start = LIVE.with(Cell::get);
    PEAK.with(|peak| peak.set(start));
    work();
    PEAK.with(Cell::get) - start
}

/// Generate one record per read so the fixture's own memory stays bounded.
struct Stream {
    part: std::io::Cursor<Vec<u8>>,
    next: usize,
    record: fn(usize) -> Vec<u8>,
}

const MESSAGES: usize = 12_000;

impl Read for Stream {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        loop {
            let count = self.part.read(out)?;
            if count > 0 || out.is_empty() || self.next > MESSAGES + 1 {
                return Ok(count);
            }
            self.part = std::io::Cursor::new((self.record)(self.next));
            self.next += 1;
        }
    }
}

impl Seek for Stream {
    fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
        if from != SeekFrom::Start(0) {
            return Err(std::io::ErrorKind::Unsupported.into());
        }
        self.part = std::io::Cursor::new(vec![]);
        self.next = 0;
        Ok(0)
    }
}

fn scan_stream(parser: &mut dyn ExportParser, record: fn(usize) -> Vec<u8>, metadata: u64) {
    let mut sink = super::support::array_fixture::Counter::default();
    let growth = peak_growth(|| {
        let mut input = std::io::BufReader::new(Stream {
            part: std::io::Cursor::new(vec![]),
            next: 0,
            record,
        });
        let stats = parser
            .scan("synthetic-input", &mut input, &mut sink)
            .unwrap();
        assert_eq!(stats.elements, MESSAGES as u64);
        assert!(stats.peak_element_bytes < 4_500, "{stats:?}");
    });
    assert_eq!(sink.accepted, MESSAGES as u64);
    assert_eq!(sink.metadata, metadata);
    assert!(sink.checkpoint.is_none());
    // The ~24 MiB stream, its generator, reader, scanner and all staged
    // callbacks together should need only a few 2 KiB records at a time.
    eprintln!("12,000 records: peak live heap grew by {growth} bytes");
    assert!(growth < 64 * 1024, "scan held {growth} bytes at its peak");
}

#[test]
fn an_openrouter_room_scan_holds_one_message_at_a_time() {
    scan_stream(
        &mut OpenRouter::default(),
        |n| match n {
            0 => br#"{"version":"example","messages":{"#.to_vec(),
            n if n <= MESSAGES => format!(
                r#"{}"{n}":{{"id":"{n}","type":"user","content":"{}"}}"#,
                if n == 1 { "" } else { "," },
                "x".repeat(2048)
            )
            .into_bytes(),
            _ => b"}}".to_vec(),
        },
        0,
    );
}

#[test]
fn many_spans_scan_with_one_record_buffer() {
    let otel = polylogue_sources::origin::by_name("otel-genai").unwrap();
    let polylogue_sources::Parse::Export(mut parser) =
        (otel.open)(std::path::Path::new("trace.json")).unwrap()
    else {
        panic!("OTLP requires an export parser")
    };
    scan_stream(
        &mut *parser,
        |n| match n {
            0 => br#"{"resourceSpans":[{"scopeSpans":[{"spans":["#.to_vec(),
            n if n <= MESSAGES => format!(
                r#"{}{{"traceId":"synthetic","spanId":"{n}","name":"{}"}}"#,
                if n == 1 { "" } else { "," },
                "x".repeat(2048)
            )
            .into_bytes(),
            _ => b"]}]}]}".to_vec(),
        },
        MESSAGES as u64,
    );
    // A valid document must not produce a refused-line preamble.
    assert!(parser.begin(0, None).unwrap().is_none());
}

/// The rows a chain's names keep (`ChainNames`, what a parse set aside
/// keeps unless it lets go of them) are counted at least as large as what
/// they hold on the heap, and not more than twice as large: the workers'
/// bound on what tasks set aside keep is of what they hold.
#[test]
fn the_rows_a_chain_s_names_keep_are_counted_as_what_they_hold() {
    use polylogue_sources::chain_names::{ChainNames, NoEarlierRows};
    let mut chain = String::new();
    for n in 0..600 {
        let session = "counted";
        chain += &serde_json::json!({"type":"user","uuid":format!("u{n}"),"sessionId":session,
            "message":{"role":"user","content":format!("a question {n} {}", "q".repeat(300))}})
        .to_string();
        chain.push('\n');
        // A response written as three records: text, a tool call, more text.
        let key = format!("response-{n}");
        for (part, content) in [
            serde_json::json!([{"type":"text","text":format!("an answer {n} {}", "a".repeat(800))}]),
            serde_json::json!([{"type":"tool_use","id":format!("call-{n}"),"name":"Bash",
                "input":{"command":format!("ls {}", "c".repeat(200)),"description":"list"}}]),
            serde_json::json!([{"type":"text","text":"b".repeat(400)}]),
        ]
        .into_iter()
        .enumerate()
        {
            chain += &serde_json::json!({"type":"assistant","uuid":format!("a{n}-{part}"),"sessionId":session,
                "message":{"id":key,"role":"assistant","model":"model","content":content}})
            .to_string();
            chain.push('\n');
        }
    }
    let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
    let parser =
        (origin.open)(std::path::Path::new("/home/op/.claude/projects/-p/s.jsonl")).unwrap();
    let (steps, _) = parser.steps(None, chain.as_bytes(), 0, false).unwrap();
    let mut outputs: Vec<_> = steps.into_iter().map(|step| step.output).collect();
    let mut names = ChainNames::new(NoEarlierRows);
    for output in &mut outputs {
        names.settle(output).unwrap();
    }
    let counted = names.held_bytes();
    // What dropping the names gives back is what they held.
    let with_names = LIVE.with(Cell::get);
    drop(names);
    let held = (with_names - LIVE.with(Cell::get)) as u64;
    assert!(
        counted >= held && counted <= 2 * held,
        "{counted} bytes counted for {held} held"
    );
}
