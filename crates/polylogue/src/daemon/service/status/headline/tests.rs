//! The headline while the index is filled from empty (docs/operations.md,
//! What it shows), over a real daemon's status with the fill's facts set
//! by hand.
use super::*;
use crate::protocol::status::time_left::{KindLeft, TimeLeft, WorkKind};
use polylogue_store::index::file::IndexStart;

/// A caught-up daemon's status, owned, to set a fill's facts on.
fn status_of(daemon: &crate::test_daemon::TestDaemon) -> Answer {
    let answer = crate::daemon::service::status::answer(&daemon.daemon, None, false, false);
    match answer.outcome {
        Outcome::Ok(status) | Outcome::Empty(status) | Outcome::Degraded { value: status, .. } => {
            status
        }
        other => panic!("{other:?}"),
    }
}

fn parsing(kind: WorkKind, pending: u64, left: Option<[u64; 2]>) -> KindLeft {
    KindLeft {
        kind,
        pending,
        unit: String::new(),
        estimated: true,
        at_least: false,
        per_second: None,
        rate_seconds: None,
        left_seconds: left,
        words: String::new(),
    }
}

/// `status` in the middle of a rebuild: `messages` indexed, `pending`
/// estimated, conversation and hook files with their own time left.
fn rebuilding(mut status: Answer, messages: u64, pending: u64) -> Answer {
    status.caught_up = false;
    let store = status.store.as_mut().unwrap();
    store.index_start = Some(IndexStart::TablesChanged);
    store.messages = messages;
    status.missing = vec![
        Missing::files(MissingKind::FilesNotRead, "claude-code", 25_818),
        Missing::files(MissingKind::FilesNotRead, "hook-spool", 5_589),
    ];
    status.time_left = Some(TimeLeft {
        kinds: vec![
            parsing(WorkKind::Parsing, pending, Some([6_424, 9_259])),
            parsing(WorkKind::ParsingHooks, 5_589, Some([6_641, 15_438])),
            parsing(WorkKind::Search, 72_385, None),
        ],
        left_seconds: None,
        words: String::new(),
    });
    status
}

#[test]
fn a_rebuild_leads_the_headline_with_how_far_and_the_time_left() {
    let daemon = crate::test_daemon::start("synthetic source");
    let status = rebuilding(status_of(&daemon), 87_913, 16_384_335);
    let note = "Drive declined to serve 2 AI Studio prompt revisions".to_owned();
    assert_eq!(
        of(&status, [note.clone()], 0),
        Headline {
            state: HeadlineState::Problem,
            words: format!(
                "rebuilding the index: 87,913 of about 16.5 million messages (0.5%) · 1 h 51 min to 4 h 18 min left · {note}"
            ),
            problems: vec![note.clone()],
            line: format!(
                "rebuilding the index: 87,913 of about 16.5 million messages (0.5%) · 1 h 51 min to 4 h 18 min left · {note}"
            ),
        }
    );
    // Without a problem it is work, not a problem.
    let headline = of(&status, [], 0);
    assert_eq!(headline.state, HeadlineState::Working);
    assert_eq!(
        headline.words,
        "rebuilding the index: 87,913 of about 16.5 million messages (0.5%) · 1 h 51 min to 4 h 18 min left"
    );
    // An archive that had no index is being built, not rebuilt.
    let mut first = status;
    first.store.as_mut().unwrap().index_start = Some(IndexStart::NoIndex);
    assert!(
        of(&first, [], 0)
            .words
            .starts_with("building the index: 87,913 of about"),
        "{:?}",
        of(&first, [], 0)
    );
}

/// The estimate of what is pending shrinks as files are parsed: the total
/// is never below what is indexed and the share stays below 100%.
#[test]
fn a_shrinking_estimate_never_shows_less_than_is_indexed() {
    let daemon = crate::test_daemon::start("synthetic source");
    let status = status_of(&daemon);
    let cases = [
        (
            12_700_000,
            1,
            "12,700,000 of about 12.8 million messages (99%)",
        ),
        (12_400, 50, "12,400 of about 13,000 messages (99%)"),
        (3, 1, "3 of about 4 messages (75%)"),
        (0, 9_000, "0 of about 9,000 messages (0.0%)"),
    ];
    for (messages, pending, words) in cases {
        let headline = of(&rebuilding(status_clone(&status), messages, pending), [], 0);
        assert_eq!(
            headline.words,
            format!("rebuilding the index: {words} · 1 h 51 min to 4 h 18 min left")
        );
    }
}

fn status_clone(status: &Answer) -> Answer {
    serde_json::from_value(serde_json::to_value(status).unwrap()).unwrap()
}

/// Before parsing has an estimate the count is in files, once this run
/// has counted them, and before that in messages indexed; without a time
/// left for every kind of parsing the headline says so.
#[test]
fn before_an_estimate_the_rebuild_counts_files_or_messages() {
    let daemon = crate::test_daemon::start("synthetic source");
    let mut status = rebuilding(status_of(&daemon), 2, 0);
    status.time_left = None;
    let read = status
        .files
        .as_ref()
        .unwrap()
        .total(polylogue_store::read::FileState::Read);
    assert_eq!(read, 1);
    assert_eq!(
        of(&status, [], 0).words,
        "rebuilding the index: 1 of 31,408 files parsed · not enough yet to say how long"
    );
    status.files.as_mut().unwrap().from_previous_run = true;
    assert_eq!(
        of(&status, [], 0).words,
        "rebuilding the index: 2 messages so far · not enough yet to say how long"
    );
}

/// A failure that stands until someone changes the machine leads the
/// rebuild; with no rebuild the first problem leads as before.
#[test]
fn a_problem_that_needs_the_machine_changed_leads_a_rebuild() {
    let daemon = crate::test_daemon::start("synthetic source");
    let mut status = rebuilding(status_of(&daemon), 87_913, 16_384_335);
    status.loop_status.last_report.errors = vec![polylogue_model::Failure {
        subject: "/home/op/.codex".into(),
        cause: polylogue_model::Cause::Environment,
        code: polylogue_model::Code::Io,
        message: "permission denied".into(),
    }];
    let note = "Drive declined to serve 2 AI Studio prompt revisions".to_owned();
    let denied = "/home/op/.codex: permission denied".to_owned();
    let headline = of(&status, [note.clone(), denied.clone()], 0);
    assert_eq!(headline.state, HeadlineState::Problem);
    assert_eq!(
        headline.words,
        format!(
            "{denied} · rebuilding the index: 87,913 of about 16.5 million messages (0.5%) · 1 h 51 min to 4 h 18 min left"
        )
    );
    status.store.as_mut().unwrap().index_start = None;
    assert_eq!(of(&status, [note.clone(), denied.clone()], 0).words, note);
    // A status caught up has no fill running, whatever an older snapshot
    // of the index still records.
    status.store.as_mut().unwrap().index_start = Some(IndexStart::TablesChanged);
    status.caught_up = true;
    assert_eq!(of(&status, [note.clone(), denied], 0).words, note);
}

/// Capture that stands still leads the headline, and nothing is up to date.
#[test]
fn stalled_capture_leads_the_headline() {
    let daemon = crate::test_daemon::start("synthetic source");
    let since = daemon.daemon.clock.now_ms() - 62 * 60_000;
    daemon.daemon.status.update(|status| {
        status.capture_stalled = Some(polylogue_engine::CaptureStall {
            since: polylogue_model::Timestamp::from_unix_ms(since).unwrap(),
            files: 14,
            path: "/synthetic/session.jsonl".into(),
        });
    });
    let status = status_of(&daemon);
    assert!(!status.caught_up && !status.caught_up_recently);
    assert_eq!(status.headline.state, HeadlineState::Problem);
    assert!(
        status.headline.words.starts_with("capture stalled since ")
            && status.headline.words.contains("14 files have grown"),
        "{}",
        status.headline.words
    );
}

/// A tool reports its quota only while it works: a reading of yesterday is
/// not the use of today.
#[test]
fn an_old_quota_reading_says_its_age_in_the_line() {
    let daemon = crate::test_daemon::start("synthetic source");
    let mut status = status_of(&daemon);
    let now = 1_798_100_000_000;
    let window = |tool: &str, ago_ms: i64| {
        serde_json::from_value(serde_json::json!({
            "tool": tool, "limit": "seven_day", "window_minutes": 10_080, "state": "measured",
            "used_percent": 40.0, "measured_at": polylogue_model::Timestamp::from_unix_ms(now - ago_ms),
        }))
        .unwrap()
    };
    status.quota = vec![
        window("codex", 59 * 60_000),
        window("claude-code", 27 * 3_600_000),
    ];
    assert_eq!(
        super::line(&status, "up to date".into(), now),
        "up to date · codex 7d 40% · claude-code 7d 40% (1d 3h ago)"
    );
}
