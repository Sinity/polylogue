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

/// Reads `config.roots.home` into a new archive under `root`, imports `exports`,
/// and waits for summaries and search; returns the index's path.
fn build(root: &Path, config: Config, exports: &[PathBuf]) -> PathBuf {
    let (archive, lock) = Archive::open_or_create(root).expect("open the archive");
    let mut engine = Engine::new(config, archive).expect("start the engine");
    let pass = engine.run_until_idle().expect("a pass");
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
        index_rows::Queued::default(),
        "composition, summaries and search are done"
    );
    index
}

fn assert_same(first: &Path, second: &Path, holds: &[&str]) {
    let comparison = index_rows::compare(first, second, 5).expect("compare");
    assert_eq!(comparison.entries, index_rows::Entries::Places);
    assert!(comparison.differences.is_empty(), "{comparison}");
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
            "transcript_line",
            "search prose",
            "search output_fts",
        ],
    );
}

/// An index built again from one archive names the same revision numbers, so
/// one wrong number is a difference.
#[test]
fn an_index_built_again_from_its_archive_holds_the_same_numbers() {
    let morrow = Morrow::lay_out(MorrowSet::Main);
    let root = morrow.dir.path().join("archive");
    build(&root, morrow.config(), &[]);
    let aside = morrow.dir.path().join("index-aside");
    std::fs::rename(root.join("index"), &aside).expect("set the index aside");
    let first = aside.join("index.db");
    let second = build(&root, morrow.config(), &[]);

    let same = index_rows::compare(&first, &second, 5).expect("compare");
    assert_eq!(same.entries, index_rows::Entries::Numbers);
    assert!(same.differences.is_empty(), "{same}");

    let index = rusqlite::Connection::open(&second).expect("open the index");
    let changed = index
        .execute(
            "UPDATE parse_state SET latest_revision = latest_revision + 1
             WHERE (input_pk, chain) = (SELECT input_pk, chain FROM parse_state
                                        WHERE latest_revision IS NOT NULL LIMIT 1)",
            [],
        )
        .expect("one wrong number");
    assert_eq!(changed, 1);
    drop(index);
    let wrong = index_rows::compare(&first, &second, 5).expect("compare");
    let [difference] = wrong.differences.as_slice() else {
        panic!("one table differs: {wrong}");
    };
    assert_eq!(
        (difference.table.as_str(), difference.only),
        ("parse_state", (1, 1))
    );
    assert!(wrong.to_string().starts_with("one archive: "), "{wrong}");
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
        roots: polylogue_engine::Roots::new(home.clone()),
        workers,
        reader_memory_bytes: 128 << 20,
        bytes_in_flight: 1 << 20,
        machine: "test-machine".into(),
        host: "test".into(),
        chunk,
        live_every: std::time::Duration::from_secs(2),
        capture_stall_after: polylogue_engine::STALLED_AFTER,
        replace_above: 1 << 30,
        captures: true,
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
