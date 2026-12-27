//! The stored view of generated Claude Code activity equals the view the
//! docs say Polylogue shows for it, however its files arrive: in any order,
//! whole or in appends cut at any byte, with restarts and index rebuilds
//! between the steps. Idempotent ingest, append equivalence, order
//! independence and rebuild equivalence are deliveries of that statement;
//! beside it, the search index and the record are compared with a delivery
//! of the files whole.

mod revisions;

use polylogue_testkit::activity::{ActivityPart, ToolResult};
use polylogue_testkit::{
    Activity, ClaudeHome, File, Transcript, View, delete_index, index_differences, search_index,
    set_index_aside,
};

use super::generate::{Providers, activity, delivered_activity, delivered_files};
use super::{archive_inventory, check_rebuild_archive, settle};
use polylogue_testkit::schedule::{
    Schedule, ScheduleStep, WHOLE_FILES, deliver, deliver_beside, path_of, store_pass,
};
use proptest::prelude::*;
use proptest::test_runner::{FileFailurePersistence, TestRunner};
use std::cell::Cell;
use std::fs;

/// Two resumes of one session, one copying it whole and one copying a
/// resume of it, store each record once: in the session it came from.
#[test]
fn a_copied_record_is_stored_once() {
    let at = 1_772_359_200_000;
    let mut parent = Transcript::new("5e551000-0000-4000-8000-000000000001", "/home/op/morrow");
    parent.prompt("a1", None, at, "parse the dates");
    parent.response(
        "a2",
        Some("a1"),
        at + 1_000,
        vec![
            ActivityPart::text("running them"),
            ActivityPart::call("toolu_1", "cargo test"),
        ],
    );
    parent.results(
        "a3",
        Some("a2"),
        at + 2_000,
        vec![ToolResult::error("toolu_1", "one test fails")],
    );
    parent.response(
        "a4",
        Some("a3"),
        at + 3_000,
        vec![ActivityPart::text("fixed")],
    );
    let mut first = Transcript::resuming(
        "5e551000-0000-4000-8000-000000000002",
        "/home/op/morrow",
        0,
        4,
    );
    first.prompt("b1", Some("a4"), at + 90_000, "and the times");
    let mut second = Transcript::resuming(
        "5e551000-0000-4000-8000-000000000003",
        "/home/op/morrow",
        1,
        5,
    );
    second.prompt("c1", Some("b1"), at + 180_000, "grün");
    let activity = Activity {
        sessions: vec![parent, first, second],
    };
    let home = ClaudeHome::new();
    let files = activity.claude_code_files();
    deliver(&home, &files, &Schedule::whole(&files));
    let view = View::stored(&home);
    assert_eq!(view, activity.expected());
    let stored: Vec<(&str, Vec<&str>)> = view
        .sessions
        .iter()
        .map(|s| {
            (
                s.id.as_str(),
                s.messages.iter().map(|m| m.id.as_str()).collect(),
            )
        })
        .collect();
    assert_eq!(
        stored,
        [
            (
                "claude-code:5e551000-0000-4000-8000-000000000001",
                vec![
                    "claude-code:a1",
                    "claude-code:a2",
                    "claude-code:a3",
                    "claude-code:a4"
                ]
            ),
            (
                "claude-code:5e551000-0000-4000-8000-000000000002",
                vec!["claude-code:b1"]
            ),
            (
                "claude-code:5e551000-0000-4000-8000-000000000003",
                vec!["claude-code:c1"]
            ),
        ]
    );
    assert_eq!(
        view.sessions[2].read,
        ["a1", "a2", "a3", "a4", "b1", "c1"].map(|id| format!("claude-code:{id}"))
    );
}

/// A file whose first line arrives in three appends, each stored before the
/// next, is stored as one record when it completes (docs/archive.md, an
/// incomplete suffix waits at its recorded byte length).
#[test]
fn a_first_line_written_in_three_pieces_is_stored() {
    let at = 1_772_359_200_000;
    let mut session = Transcript::new("5e551000-0000-4000-8000-000000000001", "/home/op/morrow");
    session.prompt("a1", None, at, "parse the dates");
    session.response(
        "a2",
        Some("a1"),
        at + 1_000,
        vec![ActivityPart::text("done")],
    );
    let activity = Activity {
        sessions: vec![session],
    };
    let files = activity.claude_code_files();
    let end = files[0].bytes.len();
    let schedule = Schedule {
        chunk: WHOLE_FILES,
        steps: vec![
            ScheduleStep::Write { file: 0, end: 10 },
            ScheduleStep::Store,
            ScheduleStep::Write { file: 0, end: 20 },
            ScheduleStep::Store,
            ScheduleStep::Write { file: 0, end },
            ScheduleStep::Store,
        ],
    };
    let home = ClaudeHome::new();
    drop(deliver(&home, &files, &schedule));
    assert_eq!(View::stored(&home), activity.expected());
}

/// The first store captures one row. The three committed afterwards must
/// already be in the index before a rebuild gets a chance to read the source.
#[test]
fn delivery_includes_the_last_database_rows() {
    let home = ClaudeHome::new();
    let schedule = Schedule {
        chunk: WHOLE_FILES,
        steps: vec![
            ScheduleStep::Database { rows: 1 },
            ScheduleStep::Store,
            ScheduleStep::Database { rows: 3 },
        ],
    };
    let (_engine, _lock) = deliver(&home, &[], &schedule);
    let path = home.home.join(".codex/state_5.sqlite");
    let db = rusqlite::Connection::open(&path).unwrap();
    let committed: Vec<(i64, String)> = db
        .prepare("SELECT id,body FROM kept ORDER BY id")
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(committed.len(), 4);
    let bytes = archived(&home, &path, None);
    let mut captured: Vec<_> = std::str::from_utf8(&bytes)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|row| row["t"] == "kept")
        .map(|row| {
            (
                row["r"]["id"].as_i64().unwrap(),
                row["r"]["body"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    captured.sort();
    assert_eq!(captured, committed);
    assert_eq!(
        home.count("SELECT count AS n FROM parse_unused WHERE item='field:kept.id'"),
        4
    );
}

fn archived(home: &ClaudeHome, path: &std::path::Path, original: Option<u64>) -> Vec<u8> {
    let input = home
        .read(|r| {
            r.known_watched_input_at(
                &home.config(WHOLE_FILES).machine,
                path.as_os_str().as_encoded_bytes(),
            )
        })
        .unwrap();
    let (chain, len) = match original {
        // The first chain.
        Some(len) => {
            let first = format!(
                "SELECT min(number) AS n FROM inputs.chain WHERE input = '{}'",
                input.input_id
            );
            (home.count(&first), len)
        }
        None => (input.chain.unwrap(), input.stored),
    };
    let bytes = home.read(|r| r.stored_chain(&input.input_id, chain, len));
    bytes
        .read_range(
            &polylogue_store::paths::HomePaths::of(&home.root).blobs(),
            0,
            len,
        )
        .unwrap()
}

fn check_providers(home: &ClaudeHome, model: &super::generate::Providers) -> View {
    let view = View::stored(home);
    for rollout in &model.rollouts {
        rollout.check(home, &view);
    }
    for n in 0..model.conversations {
        let session =
            polylogue_model::SessionId::parse(&format!("chatgpt:conversation-{n}")).unwrap();
        let actual: Vec<_> = home
            .read(|r| r.messages(&session, true))
            .iter()
            .map(|m| (m.id.to_string(), m.text()))
            .collect();
        let text = if model.newer && n == 1 {
            "revised prompt".to_owned()
        } else {
            format!("export text {n} ").repeat(20)
        };
        let mut wanted = vec![(format!("chatgpt:m{n}"), text)];
        if model.newer {
            wanted.push((format!("chatgpt:a{n}"), format!("reply a{n}")));
        }
        assert_eq!(actual, wanted);
    }
    if model.newer && model.conversations > 0 {
        use polylogue_model::{Block, SessionId};
        let branch = SessionId::parse("chatgpt:conversation-0-branch").unwrap();
        let messages = home.read(|r| r.messages(&branch, true));
        let ids: Vec<_> = messages.iter().map(|m| m.id.native().as_str()).collect();
        assert_eq!(ids, ["m0", "run", "output", "b0"]);
        assert!(
            matches!(&messages[1].blocks[..], [Block::ToolCall{call_id:Some(id),..}] if id=="run")
        );
        assert!(
            matches!(&messages[2].blocks[..], [Block::ToolResult{call_id:Some(id),output:Some(value),..}] if id=="run" && value==&model.conversations.to_string())
        );
        assert!(
            matches!(&messages[3].blocks[..], [Block::Text{text},Block::Image(asset)] if text=="reply b0" && asset.source_id==Some(format!("file-{}",model.conversations)))
        );
    }
    view
}

/// Seeds of past failures are kept beside this file; cargo runs
/// integration tests from the package directory.
fn generated_config() -> ProptestConfig {
    ProptestConfig {
        cases: 16,
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(
            "tests/engine/properties/generated/oracle-regressions.txt",
        ))),
        ..ProptestConfig::default()
    }
}

proptest! {
    #![proptest_config(generated_config())]

    /// However the files arrive, the stored view is the expected one; another
    /// pass then reads nothing and changes nothing, and the search index is
    /// the one a delivery of the files whole builds.
    #[test]
    fn the_stored_view_is_the_expected_view((activity, files, schedule) in delivered_activity()) {
        let expected = activity.expected();
        let home = ClaudeHome::new();
        let (mut engine, _lock) = deliver(&home, &files, &schedule);
        prop_assert_eq!(&View::stored(&home), &expected);
        let again = store_pass(&mut engine);
        prop_assert_eq!((again.inputs_changed, again.bytes_read), (0, 0));
        prop_assert_eq!(&View::stored(&home), &expected);
        drop((engine, _lock));

        let whole = ClaudeHome::new();
        drop(deliver(&whole, &files, &Schedule::whole(&files)));
        prop_assert_eq!(&View::stored(&whole), &expected);
        prop_assert_eq!(search_index(&home), search_index(&whole));
    }

    /// Deleting the index and storing again gives the expected view, even
    /// with the files gone, and adds no row to the record but the
    /// observation that each file went.
    #[test]
    fn a_rebuild_gives_the_expected_view_and_adds_nothing(activity in activity(), files_gone in any::<bool>()) {
        let files = activity.claude_code_files();
        let home = ClaudeHome::new();
        drop(deliver(&home, &files, &Schedule::whole(&files)));
        let before = archive_inventory(&home);
        if files_gone {
            for file in &files {
                fs::remove_file(path_of(&home, file)).unwrap();
            }
        }
        delete_index(&home.root);
        let (mut engine, _lock) = home.engine(WHOLE_FILES);
        store_pass(&mut engine);
        prop_assert_eq!(View::stored(&home), activity.expected());
        let removed = if files_gone { files.len() } else { 0 };
        check_rebuild_archive(before, archive_inventory(&home), removed)?;
    }
}

/// Claude Code files, Codex rollouts and an export give the view of a
/// delivery of them whole on every schedule, beside a file whose parse
/// always fails, and the index rows a build from the stored bytes gives.
/// The parts share the drawn cases out, so that no one test takes the
/// time of them all.
mod every_schedule_gives_the_view_of_a_whole_delivery {
    use super::schedule_part;

    #[test]
    fn first() {
        schedule_part(0);
    }
    #[test]
    fn second() {
        schedule_part(1);
    }
    #[test]
    fn third() {
        schedule_part(2);
    }
    #[test]
    fn fourth() {
        schedule_part(3);
    }
    #[test]
    fn fifth() {
        schedule_part(4);
    }
    #[test]
    fn sixth() {
        schedule_part(5);
    }
    #[test]
    fn seventh() {
        schedule_part(6);
    }
}

const SCHEDULE_PARTS: usize = 7;

/// Every part draws the same cases, the saved seeds first, and checks each
/// seventh of them.
fn schedule_part(part: usize) {
    let mut runner = TestRunner::new(generated_config());
    let drawn = Cell::new(0);
    // Set while a case is checked, and so after one that failed: what
    // proptest draws then are smaller forms of it, all for this part.
    let checking = Cell::new(false);
    let outcome = runner.run(
        &(delivered_files(), any::<bool>()),
        |((files, schedule, model), broken)| {
            let case = drawn.replace(drawn.get() + 1);
            if case % SCHEDULE_PARTS != part && !checking.get() {
                return Ok(());
            }
            checking.set(true);
            check_schedule(&files, &schedule, &model, broken)?;
            checking.set(false);
            Ok(())
        },
    );
    if let Err(failure) = outcome {
        panic!("{failure}\n{runner}");
    }
}

fn check_schedule(
    files: &[File],
    schedule: &Schedule,
    model: &Providers,
    broken: bool,
) -> Result<(), TestCaseError> {
    let broken = broken.then_some("broken.jsonl");
    let whole = ClaudeHome::new();
    drop(deliver_beside(
        &whole,
        files,
        &Schedule::whole(files),
        broken,
    ));
    let expected = check_providers(&whole, model);
    prop_assert!(
        !expected
            .sessions
            .iter()
            .any(|session| session.id.ends_with(":broken"))
    );
    let home = ClaudeHome::new();
    let (engine, lock) = deliver_beside(&home, files, schedule, broken);
    settle(&engine);
    drop((engine, lock));
    prop_assert_eq!(&check_providers(&home, model), &expected);
    // Built again, reading other parts, the index has the same rows. The
    // broken file parses there, so it is left out.
    if broken.is_none() {
        let kept = set_index_aside(&home);
        let (mut engine, lock) = home.engine(1000);
        store_pass(&mut engine);
        settle(&engine);
        drop((engine, lock));
        prop_assert_eq!(&check_providers(&home, model), &expected);
        prop_assert_eq!(index_differences(&kept, &home.index_db()), "");
    }
    Ok(())
}
