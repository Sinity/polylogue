//! Files saved again with other contents, as cases: what a reader is shown
//! of each chain, however the files arrive and after a rebuild
//! (docs/archive.md, parses).
use super::repeated_chains::{capture_log, unnamed};
use polylogue_model::SessionId;
use polylogue_testkit::schedule::{Schedule, ScheduleStep, WHOLE_FILES};
use polylogue_testkit::{
    ClaudeHome, File, FileCase, Schedules, check, claude_assistant as assistant, claude_file,
    claude_user as user,
};

fn sorted(mut texts: Vec<String>) -> Vec<String> {
    texts.sort();
    texts
}

/// A transcript and a capture log saved as `a`, `b`, `a`, `b` have two
/// chains each, and every chain keeps its messages. The latest supplies the
/// answer; a streaming copy with the same blocks lends its model and usage.
#[test]
fn repeated_contents_keep_each_chain_and_its_statements() {
    let a = user("u1", "same", "first prompt")
        + &assistant("a1", "same", "first answer")
        + &unnamed("same", "only in a")
        + &user("u2", "other", "another session");
    let b = user("u1", "same", "first prompt")
        + &assistant("a1", "same", "edited answer")
        + &unnamed("same", "only in b");
    let mut copy: serde_json::Value =
        serde_json::from_str(&assistant("a1", "same", "edited answer")).unwrap();
    copy["message"]["stop_reason"] = serde_json::Value::Null;
    copy["message"]["model"] = serde_json::json!("fixture-model");
    copy["message"]["usage"] = serde_json::json!({"input_tokens": 7});
    let home = ClaudeHome::new();
    let spool = home.config(WHOLE_FILES).spool_dir("browser-capture");
    let log = |captures: &[&[&str]]| File {
        path: spool
            .strip_prefix(&home.home)
            .unwrap()
            .join("gemini/same.json"),
        bytes: capture_log(captures),
    };
    let captured_a = || log(&[&["a question", "an answer"]]);
    let captured_b = || log(&[&["a question"], &["a question", "another answer"]]);
    let files = [
        claude_file("same.jsonl", &a),
        captured_a(),
        claude_file("same.jsonl", &b),
        captured_b(),
        claude_file("same.jsonl", &a),
        captured_a(),
        claude_file("same.jsonl", &b),
        captured_b(),
        claude_file("metadata.jsonl", &format!("{copy}\n")),
    ];
    // Every contents stored before the next, the third failing once.
    let mut steps = Vec::new();
    for file in 0..files.len() {
        steps.push(ScheduleStep::Rewrite { file });
        if file == 2 {
            steps.push(ScheduleStep::FailsOnce);
        }
        steps.push(ScheduleStep::Store);
    }
    check(FileCase {
        files: &files,
        schedules: Schedules::Saved(&[Schedule {
            chunk: WHOLE_FILES,
            steps,
        }]),
        shows: &|home| {
            let same = SessionId::parse("claude-code:same").unwrap();
            let shown = home.read(|reader| reader.messages(&same, false));
            let answer = shown.iter().find(|m| m.id.native().as_str() == "a1");
            let answer = answer.unwrap();
            assert_eq!(answer.text(), "edited answer");
            assert_eq!(answer.model.as_deref(), Some("fixture-model"));
            assert_eq!(answer.usage.input, Some(7));
            // A message named by its content leaves with the contents that
            // held it; one with its own ID stays.
            assert_eq!(
                sorted(home.texts("same")),
                ["edited answer", "first prompt", "only in b"]
            );
            assert_eq!(home.texts("other"), ["another session"]);
            let captured = SessionId::parse("gemini-app:same").unwrap();
            let captured = home.read(|reader| reader.messages(&captured, false));
            let captured: Vec<_> = captured.iter().map(|m| m.text()).collect();
            assert_eq!(captured, ["a question", "another answer"]);
            assert_eq!(
                home.count(
                    "SELECT count(*) AS n FROM (SELECT DISTINCT input, chain FROM inputs.revision)"
                ),
                5
            );
            assert_eq!(
                home.count(
                    "SELECT count(DISTINCT chain) AS n FROM message_parse
                     WHERE message_id='claude-code:u1'"
                ),
                2
            );
            // The selected, the older and the lending statement.
            assert_eq!(
                home.count(
                    "SELECT count(*) AS n FROM message_parse WHERE message_id='claude-code:a1'"
                ),
                3
            );
            let lent = home.read(|reader| {
                reader.query(
                    "SELECT r.field_group, (SELECT count(*) FROM inputs.chain c JOIN input_key i ON i.id=c.input
                         WHERE i.pk=p.input_pk AND c.number<=p.chain) AS chain FROM message m
                     JOIN message_route r ON r.message_pk=m.pk
                     JOIN message_parse p ON p.pk=r.statement_pk
                     WHERE m.id='claude-code:a1' ORDER BY r.field_group",
                    &[],
                )
            });
            let lent: Vec<_> = lent
                .iter()
                .map(|row| (row["field_group"].as_str().unwrap(), row["chain"].as_i64()))
                .collect();
            assert_eq!(lent, [("model", Some(1)), ("usage", Some(1))]);
        },
    });
}

/// A file goes from `abc` to `abX` and back to a longer `abcd`, then grows:
/// one session shows every branch, with the diverging record in a chain of
/// its own, also when the index was built again before the growth.
#[test]
fn a_reverted_file_that_grows_shows_every_branch() {
    let base = user("a", "revert", "First prompt") + &user("b", "revert", "Second prompt");
    let first = base.clone() + &user("c", "revert", "Original branch");
    let diverged = base + &user("different", "revert", "Older branch kept");
    let restored = first.clone() + &user("d", "revert", "Restored branch continued");
    let grown = restored.clone()
        + &user("e", "revert", "Appended prompt")
        + &assistant("f", "revert", "Appended answer");
    let files =
        [&first, &diverged, &restored, &grown].map(|bytes| claude_file("revert.jsonl", bytes));
    let mut steps = Vec::new();
    for file in 0..files.len() {
        if file == 3 {
            steps.push(ScheduleStep::Rebuild);
        }
        steps.extend([ScheduleStep::Rewrite { file }, ScheduleStep::Store]);
    }
    check(FileCase {
        files: &files,
        schedules: Schedules::Saved(&[Schedule {
            chunk: WHOLE_FILES,
            steps,
        }]),
        shows: &|home| {
            assert_eq!(
                sorted(home.texts("revert")),
                [
                    "Appended answer",
                    "Appended prompt",
                    "First prompt",
                    "Older branch kept",
                    "Original branch",
                    "Restored branch continued",
                    "Second prompt",
                ]
            );
            assert_eq!(home.count("SELECT count(*) AS n FROM parse_state"), 3);
            assert_eq!(
                home.count(
                    "SELECT count(*) AS n FROM message_parse WHERE chain=(
                       SELECT chain FROM message_parse WHERE message_id='claude-code:different')"
                ),
                3,
                "the two shared messages and its own"
            );
            let session = home.read(|reader| {
                reader.query(
                    "SELECT prompt_title, message_count FROM session
                     WHERE id='claude-code:revert'",
                    &[],
                )
            });
            assert_eq!(session[0]["prompt_title"].as_str(), Some("First prompt"));
            assert_eq!(session[0]["message_count"].as_i64(), Some(7));
        },
    });
}
