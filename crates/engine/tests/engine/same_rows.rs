//! Two builds of the same files hold the same index rows
//! (docs/architecture.md, one path): the index is a function of the archive,
//! whatever order its inputs arrived in and however their rows were divided
//! into transactions. Each build here reads one home into its own archive;
//! [`polylogue_store::index_rows`] compares the two table by table.

use polylogue_engine::{Config, Engine};
use polylogue_store::{Archive, index_rows};
use polylogue_testkit::activity::{Activity, ActivityPart, ToolResult, Transcript};
use polylogue_testkit::{Morrow, MorrowSet};
use std::path::{Path, PathBuf};

/// Reads `config.home` into a new archive under `root`, imports `exports`,
/// and waits for summaries and search; returns the index's path.
fn build(root: &Path, config: Config, exports: &[PathBuf]) -> PathBuf {
    let (archive, lock) = Archive::open_or_create(root).expect("open the archive");
    let mut engine = Engine::new(config, archive).expect("start the engine");
    let pass = engine.run_pass().expect("a pass");
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    if !exports.is_empty() {
        engine.import(exports).expect("import the exports");
    }
    let report = engine.writer().flush().expect("flush");
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    drop(engine);
    drop(lock);
    let index = root.join("index/index.db");
    assert_eq!(
        index_rows::pending(&index).expect("read the queues"),
        (0, 0),
        "summaries and search are done"
    );
    index
}

fn assert_same(first: &Path, second: &Path, holds: &[&str]) {
    let comparison = index_rows::compare(first, second, 5).expect("compare");
    let differences: String = comparison
        .differences
        .iter()
        .map(ToString::to_string)
        .collect();
    assert!(differences.is_empty(), "{differences}");
    for table in holds {
        let rows = comparison
            .tables
            .iter()
            .find(|(name, _)| name == table)
            .map_or(0, |(_, rows)| *rows);
        assert!(rows > 0, "{table} was compared with rows in it");
    }
}

/// The example archive, read by three workers and by one.
#[test]
fn the_example_archive_built_twice_holds_the_same_rows() {
    let morrow = Morrow::lay_out(MorrowSet::Main);
    let exports: Vec<PathBuf> = [
        "chatgpt/export/conversations.json",
        "claude-ai/export/conversations.json",
        "polylogue/delivery.jsonl",
    ]
    .iter()
    .map(|path| polylogue_testkit::morrow_dir().join(path))
    .collect();
    let first = build(&morrow.dir.path().join("first"), morrow.config(), &exports);
    let second = build(
        &morrow.dir.path().join("second"),
        Config {
            workers: 1,
            ..morrow.config()
        },
        &exports,
    );
    assert_same(
        &first,
        &second,
        &[
            "session",
            "message",
            "block",
            "tool_call",
            "event",
            "message_parse",
            "transcript_line",
            "search text_fts",
            "search output_fts",
        ],
    );
}

/// Claude Code sessions of `turns` turns each: a prompt, a response split
/// over two records that thinks and calls a tool, the tool's result, and a
/// closing response. Every third session resumes the one before it,
/// beginning with a copy of its first lines.
pub(crate) fn generated_sessions(sessions: usize, turns: usize) -> Activity {
    let mut activity = Activity::default();
    for s in 0..sessions {
        let id = format!("generated-{s:05}");
        let mut transcript = if s % 3 == 2 {
            Transcript::resuming(&id, "/home/op/work", s - 1, 4.min(turns * 4))
        } else {
            Transcript::new(&id, "/home/op/work")
        };
        let mut parent: Option<String> = None;
        for t in 0..turns {
            let at = 1_780_000_000_000 + (s * 10_000 + t * 40) as i64 * 1_000;
            let name = |part: &str| format!("{id}-{t:05}-{part}");
            let (prompt, think, call, result, close) = (
                name("prompt"),
                name("think"),
                name("call"),
                name("result"),
                name("close"),
            );
            let call_id = format!("toolu_{s:05}_{t:05}");
            transcript.prompt(
                &prompt,
                parent.as_deref(),
                at,
                &format!("session {s} turn {t}: list the files changed since the last release"),
            );
            transcript.split_response(
                Some(&prompt),
                at + 5_000,
                vec![
                    (
                        &think,
                        vec![ActivityPart::Thinking(format!(
                            "turn {t} of session {s} needs the diff against the tag"
                        ))],
                    ),
                    (
                        &call,
                        vec![
                            ActivityPart::text(&format!("Checking turn {t}.")),
                            ActivityPart::call(&call_id, &format!("git diff --stat v1.{t}")),
                        ],
                    ),
                ],
            );
            transcript.results(
                &result,
                Some(&call),
                at + 9_000,
                vec![ToolResult::ok(
                    &call_id,
                    &format!(" src/lib.rs | {t} +\n src/session_{s}.rs | 3 ++-\n 2 files changed"),
                )],
            );
            transcript.response(
                &close,
                Some(&result),
                at + 14_000,
                vec![ActivityPart::text(&format!(
                    "Two files changed in turn {t} of session {s}."
                ))],
            );
            parent = Some(close);
        }
        activity.sessions.push(transcript);
    }
    activity
}

pub(crate) fn write_files(home: &Path, activity: &Activity) {
    for file in activity.claude_code_files() {
        let path = home.join(&file.path);
        std::fs::create_dir_all(path.parent().expect("a directory")).expect("create");
        std::fs::write(path, &file.bytes).expect("write");
    }
}

/// Generated sessions read whole by three workers, and in small parts by
/// one worker: the parts of a file arrive in separate transactions.
#[test]
fn generated_sessions_built_twice_hold_the_same_rows() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let home = dir.path().join("home");
    write_files(&home, &generated_sessions(30, 12));
    let config = |workers, chunk| Config {
        clock: polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
        home: home.clone(),
        tool_dirs: Default::default(),
        workers,
        memory_budget: Default::default(),
        reader_memory_bytes: 128 << 20,
        bytes_in_flight: 1 << 20,
        machine: "test-machine".into(),
        host: "test".into(),
        chunk,
        live_every: std::time::Duration::from_secs(2),
        reads_sources: true,
    };
    let first = build(&dir.path().join("first"), config(3, 64 << 20), &[]);
    let second = build(&dir.path().join("second"), config(1, 4 << 10), &[]);
    assert_same(
        &first,
        &second,
        &[
            "session",
            "message",
            "block",
            "tool_call",
            "transcript_line",
        ],
    );
}

/// Files outside the repository, read with plans and with every message
/// composed from its parses: the same rows, and what each build cost.
/// `POLYLOGUE_COMPARE_HOME` names a home directory; `POLYLOGUE_COMPARE_BYTES`
/// bounds the bytes taken from it (files in the order of their paths'
/// hashes); `POLYLOGUE_COMPARE_SCRATCH` names where the copies and the two
/// archives go. Without the first it does nothing.
#[cfg(feature = "faults")]
#[test]
#[ignore = "reads the home POLYLOGUE_COMPARE_HOME names"]
fn a_home_named_by_the_environment_holds_the_same_rows_planned_and_composed() {
    use polylogue_store::fault::{self, Action};
    let Some(source) = std::env::var_os("POLYLOGUE_COMPARE_HOME").map(PathBuf::from) else {
        return;
    };
    let budget: u64 = std::env::var("POLYLOGUE_COMPARE_BYTES")
        .ok()
        .and_then(|bytes| bytes.parse().ok())
        .unwrap_or(u64::MAX);
    let scratch = match std::env::var_os("POLYLOGUE_COMPARE_SCRATCH") {
        Some(dir) => tempfile::tempdir_in(dir),
        None => tempfile::tempdir(),
    }
    .expect("scratch directory");
    let home = scratch.path().join("home");
    let (files, bytes) = copy_part(&source, &home, budget);
    polylogue_store::timing::set_workers_enabled(true);
    let config = || Config {
        clock: polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
        home: home.clone(),
        tool_dirs: Default::default(),
        workers: 8,
        memory_budget: Default::default(),
        reader_memory_bytes: 128 << 20,
        bytes_in_flight: 256 << 20,
        machine: "test-machine".into(),
        host: "test".into(),
        chunk: 64 << 20,
        live_every: std::time::Duration::from_secs(2),
        reads_sources: true,
    };
    fault::clear();
    let planned = Measured::of(&scratch.path().join("planned"), config());
    fault::arm("write.unplanned", "", Action::Fail, 0, u32::MAX);
    let composed = Measured::of(&scratch.path().join("composed"), config());
    fault::clear();
    println!("{files} files, {bytes} bytes of input");
    println!("composed from the parses present: {}", composed.line(bytes));
    println!("as planned: {}", planned.line(bytes));
    assert_same(&planned.index, &composed.index, &["message", "block"]);
}

/// Copies files of `source` into `home`, in the order of their paths'
/// hashes, until `budget` bytes are taken; returns the files and bytes.
#[cfg(feature = "faults")]
fn copy_part(source: &Path, home: &Path, budget: u64) -> (u64, u64) {
    fn walk(dir: &Path, found: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            match entry.file_type() {
                Ok(kind) if kind.is_dir() => walk(&path, found),
                Ok(kind) if kind.is_file() => found.push(path),
                _ => {}
            }
        }
    }
    let mut found = Vec::new();
    walk(source, &mut found);
    found.sort_by_key(|path| {
        let name = path.strip_prefix(source).expect("under the home");
        *blake3::hash(name.as_os_str().as_encoded_bytes()).as_bytes()
    });
    let (mut files, mut bytes) = (0, 0);
    for path in found {
        let size = std::fs::metadata(&path).map_or(0, |file| file.len());
        if bytes + size > budget {
            continue;
        }
        let to = home.join(path.strip_prefix(source).expect("under the home"));
        std::fs::create_dir_all(to.parent().expect("a directory")).expect("create");
        std::fs::copy(&path, &to).expect("copy");
        files += 1;
        bytes += size;
    }
    (files, bytes)
}

/// One build of a home and the work it took, from the product's own
/// records and the process's counters.
#[cfg(feature = "faults")]
struct Measured {
    index: PathBuf,
    record: polylogue_store::writer::WriterRecord,
    before: polylogue_store::writer::WriterRecord,
    threads: std::collections::BTreeMap<String, f64>,
    cpu_seconds: f64,
    written: u64,
    segment_syncs: u64,
    index_bytes: u64,
    seconds: f64,
}

#[cfg(feature = "faults")]
impl Measured {
    fn of(root: &Path, config: Config) -> Self {
        let io = || -> u64 {
            std::fs::read_to_string("/proc/self/io")
                .ok()
                .and_then(|io| {
                    io.lines()
                        .find_map(|line| line.strip_prefix("write_bytes: ")?.parse().ok())
                })
                .unwrap_or(0)
        };
        let cpu = || polylogue_store::timing::process_cpu_seconds().unwrap_or(0.0);
        let before = polylogue_store::writer::record();
        let threads_before = polylogue_store::timing::workers().len();
        let (written, cpu_before, started) = (io(), cpu(), std::time::Instant::now());
        let (archive, lock) = Archive::open_or_create(root).expect("open the archive");
        let mut engine = Engine::new(config, archive).expect("start the engine");
        let mut segment_syncs = 0;
        loop {
            let pass = engine.run_pass().expect("a pass");
            assert!(pass.errors.is_empty(), "{:?}", pass.errors);
            segment_syncs += pass.segment_syncs;
            if pass.inputs_changed == 0 && !pass.more_work {
                break;
            }
        }
        let report = engine.writer().flush().expect("flush");
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        segment_syncs += report.segment_syncs;
        drop(engine);
        drop(lock);
        let index = root.join("index/index.db");
        let mut threads = std::collections::BTreeMap::<String, f64>::new();
        for thread in polylogue_store::timing::workers()
            .into_iter()
            .skip(threads_before)
        {
            // Numbered threads of one kind are one line.
            let kind = thread
                .name
                .trim_end_matches(|c: char| c.is_ascii_digit() || c == '-');
            *threads.entry(kind.to_owned()).or_default() += thread.cpu_seconds.unwrap_or(0.0);
        }
        Self {
            record: polylogue_store::writer::record(),
            before,
            threads,
            cpu_seconds: cpu() - cpu_before,
            written: io() - written,
            segment_syncs,
            index_bytes: std::fs::metadata(&index).map_or(0, |file| file.len()),
            seconds: started.elapsed().as_secs_f64(),
            index,
        }
    }

    fn line(&self, input_bytes: u64) -> String {
        let (r, b) = (&self.record, &self.before);
        let messages = (r.messages - b.messages).max(1) as f64;
        let per = |now: u64, before: u64| (now - before) as f64 / messages;
        let threads: Vec<String> = self
            .threads
            .iter()
            .map(|(name, cpu)| format!("{name} {cpu:.1}"))
            .collect();
        format!(
            "{} messages ({} as planned, {} composed; plans {} taken, {} made again); \
             {:.2} statements, {:.0} VM steps and {:.2} pages written to the log per message; \
             {} transactions; folds read {:.2} session rows per message; \
             {} checkpoint attempts, {} incomplete, {} pressure truncations; {} segment syncs; \
             {:.2} bytes written per input byte; index.db {:.0} bytes per message; \
             CPU {:.1} s (threads: {}); {:.0} s on the clock, in a test build",
            r.messages - b.messages,
            r.planned_messages - b.planned_messages,
            r.composed_messages - b.composed_messages,
            r.plans_taken - b.plans_taken,
            r.plans_made_again - b.plans_made_again,
            per(r.statements, b.statements),
            per(r.vm_steps, b.vm_steps),
            per(r.pages_written, b.pages_written),
            r.transactions - b.transactions,
            per(r.fold_rows, b.fold_rows),
            r.checkpoints - b.checkpoints,
            r.incomplete_checkpoints - b.incomplete_checkpoints,
            r.pressure_truncations - b.pressure_truncations,
            self.segment_syncs,
            self.written as f64 / input_bytes.max(1) as f64,
            self.index_bytes as f64 / messages,
            self.cpu_seconds,
            threads.join(", "),
            self.seconds,
        )
    }
}
