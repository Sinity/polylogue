//! Run in isolation: the writer counters are process-wide. The allowance
//! sizes the same caches as the daemon. The runner sets the process limit.

use super::{WriterArchive, fork};
use crate::archive::MemoryBudget;
use crate::fixture::writer::{prose, sid, step};
use crate::{ReadPool, Reader};
use polylogue_model::{IdKind, MessageRow, Output, Session, SessionKind};
use std::ops::ControlFlow;
use std::sync::mpsc;
use std::time::{Duration, Instant};

const ALLOWANCE: u64 = 20 << 30;
const ROWS: u32 = 1000;

// Use the fixture's capture and parse submission directly. Its convenience
// writes check every stored statement after each flush, which would add a
// whole-index scan to the timed one-message append.
fn write(w: &WriterArchive, branches: std::ops::Range<u32>, append: bool) {
    let readings = branches.map(|i| {
        let name = format!("branch{i}");
        let input = format!("input-{name}");
        let start = if append { w.next_byte(&input) } else { 0 };
        let count = if append { 1 } else { ROWS };
        let mut output = Output {
            sessions: vec![Session::new(sid(&name), SessionKind::Main)],
            ..Output::default()
        };
        if i > 0 {
            output.links.push(fork(
                &format!("branch{}", i - 1),
                &name,
                Some(&format!("claude-code:branch{}-p999", i - 1)),
            ));
        }
        for j in 0..count {
            let (ordinal, at, text) = if append {
                (ROWS, 200_000, "after fork")
            } else if i == 0 && j == 0 {
                (0, 0, "anchorpoint")
            } else {
                (j, i64::from(i * ROWS + j), "question")
            };
            let offset = start + u64::from(j);
            output.messages.push(MessageRow {
                offset,
                end: offset + 1,
                id_kind: IdKind::Native,
                page_text: false,
                response: None,
                message: prose(&name, ordinal, at, text).remove(0),
                attributes: Default::default(),
            });
        }
        let batch = step(
            &input,
            "claude-code",
            &format!("/p/{name}"),
            output,
            start,
            count.into(),
        );
        let mut bytes = vec![b'r'; count as usize];
        bytes.push(b'\n');
        (batch, w.archive.prepare_bytes(bytes.as_slice()).unwrap())
    });
    for (_, parse) in w.commit_readings(readings).unwrap() {
        w.writer.send(parse).unwrap();
    }
    let report = w.writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
}

fn search(reader: &Reader<'_>, word: &str, expected: &str) {
    let mut options =
        crate::fixture::options::query_options("2026-11-01T00:00:00Z", "UTC", 0, &["claude-code"]);
    options.fields = vec!["id".into()];
    let program = crate::query::compile(&format!("messages where \"{word}\""), &options).unwrap();
    let hits = reader.query_page(&program, None).unwrap();
    assert!(!hits.more);
    assert_eq!(hits.rows.len(), 1);
    assert_eq!(hits.rows[0]["id"], expected);
}

fn transcript(reader: &Reader<'_>, branch: u32, expected: u32) {
    let selected = reader
        .select_messages(&sid(&format!("branch{branch}")), true)
        .unwrap();
    assert!(selected.parents().complete());
    let mut n = 0;
    selected
        .visit(Default::default(), |m| {
            assert_eq!(m.text(), if n == 0 { "anchorpoint" } else { "question" });
            n += 1;
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(n, expected);
}

// Each reader starts with an open snapshot, then renews it for each request.
// Dropping the senders also stops the readers if the write panics.
fn loaded(pool: &ReadPool, phase: &str, work: impl FnOnce()) -> Duration {
    std::thread::scope(|scope| {
        let mut controls = Vec::new();
        for name in ["status", "search", "transcript"] {
            let (ready, waiting) = mpsc::channel();
            let (control, commands) = mpsc::channel::<()>();
            controls.push((waiting, control));
            scope.spawn(move || {
                let mut reader = pool.reader().unwrap();
                reader.read_position().unwrap();
                ready.send(()).unwrap();
                if commands.recv().is_err() {
                    return;
                }
                let mut samples = 0;
                let mut longest = Duration::ZERO;
                loop {
                    let start = Instant::now();
                    match name {
                        "status" => assert!(reader.status(&[]).unwrap().inputs >= 5),
                        "search" => search(&reader, "anchorpoint", "claude-code:branch0-p0"),
                        _ => transcript(&reader, 1, 2 * ROWS),
                    }
                    drop(reader);
                    samples += 1;
                    longest = longest.max(start.elapsed());
                    if !matches!(
                        commands.recv_timeout(Duration::from_millis(50)),
                        Err(mpsc::RecvTimeoutError::Timeout)
                    ) {
                        break;
                    }
                    reader = pool.reader().unwrap();
                }
                eprintln!(
                    "{phase} {name} samples={samples} max_read_us={}",
                    longest.as_micros()
                );
            });
        }
        for (waiting, _) in &controls {
            waiting.recv().unwrap();
        }
        let start = Instant::now();
        for (_, control) in &controls {
            control.send(()).unwrap();
        }
        work();
        let elapsed = start.elapsed();
        drop(controls);
        elapsed
    })
}

pub(super) fn cost(sessions: u32) -> u64 {
    let budget = MemoryBudget::from_allowance(ALLOWANCE);
    let w = WriterArchive::with_memory_budget(budget);
    let pool = ReadPool::with_budget(&w.archive, 4, budget.readers().min(128 << 20)).unwrap();
    let messages = sessions * ROWS;
    let baseline = crate::writer::record();
    let start = Instant::now();
    write(&w, 0..5, false);
    w.writer.summarize().unwrap();
    let seed = start.elapsed();
    let fill = loaded(&pool, "fill", || {
        for i in (5..sessions).step_by(5) {
            write(&w, i..i + 5, false);
        }
        w.writer.summarize().unwrap();
    });
    transcript(&pool.reader().unwrap(), sessions - 1, messages);
    assert_eq!(w.next_byte("input-branch0"), u64::from(ROWS) + 1);
    let before = crate::writer::record();
    let append = loaded(&pool, "append", || {
        write(&w, 0..1, true);
        w.writer.summarize().unwrap();
    });
    let after = crate::writer::record();
    let steps = after.vm_steps - before.vm_steps;
    eprintln!(
        "messages={messages} allowance_bytes={ALLOWANCE} seed_us={} fill_including_seed_us={} append_us={} append_vm_steps={steps} append_fold_rows={} append_pages={} checkpoints={} checkpoint_pages={}",
        seed.as_micros(),
        (seed + fill).as_micros(),
        append.as_micros(),
        after.fold_rows - before.fold_rows,
        after.pages_written - before.pages_written,
        after.checkpoints - baseline.checkpoints,
        after.checkpoint_pages - baseline.checkpoint_pages,
    );
    let reader = pool.reader().unwrap();
    let status = reader.status(&[]).unwrap();
    assert_eq!(status.summaries_pending, 0);
    assert_eq!(status.search_pending, 0);
    assert_eq!(status.messages, u64::from(messages) + 1);
    search(&reader, "fork", "claude-code:branch0-p1000");
    transcript(&reader, sessions - 1, messages);
    assert_eq!(
        w.rows("SELECT count(*) AS n FROM message")[0]["n"],
        messages + 1
    );
    steps
}
