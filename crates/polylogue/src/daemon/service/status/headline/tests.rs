//! The headline while the index is filled from empty (docs/operations.md,
//! What it shows), over a real daemon's status with the fill's facts set
//! by hand.
use super::*;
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

/// The work `name` with `left` of it to do, in the time given.
fn row(name: &str, left: u64, time: Option<[u64; 2]>, missing: Vec<Missing>) -> Stage {
    Stage {
        name: name.to_owned(),
        total: Some(left),
        left_seconds: time,
        missing,
        ..Stage::default()
    }
}

/// `status` in the middle of a rebuild: `messages` processed, `pending`
/// estimated, conversation and hook files with their own time left.
fn rebuilding(mut status: Answer, messages: u64, pending: u64) -> Answer {
    status.caught_up = false;
    let store = status.store.as_mut().unwrap();
    store.index_start = Some(IndexStart::TablesChanged);
    store.totals.as_mut().unwrap().messages = 2;
    let files = |kind, count| vec![Missing::counted(kind, count, false)];
    status.work = vec![
        Stage {
            estimated: true,
            done: messages,
            ..row(
                stages::PARSING,
                messages + pending,
                Some([6_424, 9_259]),
                files(MissingKind::IndexBuilding, 25_818),
            )
        },
        row(
            stages::PARSING_HOOKS,
            5_589,
            Some([6_641, 15_438]),
            files(MissingKind::FilesNotRead, 5_589),
        ),
        row(stages::SEARCH, 72_385, None, Vec::new()),
    ];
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
                "rebuilding the index: 87,913 of about 16.5 million messages processed this run (0.5%) · 1 h 51 min to 4 h 18 min left · {note}"
            ),
            problems: vec![note.clone()],
            line: format!(
                "rebuilding the index: 87,913 of about 16.5 million messages processed this run (0.5%) · 1 h 51 min to 4 h 18 min left · {note}"
            ),
        }
    );
    // Without a problem it is work, not a problem.
    let headline = of(&status, [], 0);
    assert_eq!(headline.state, HeadlineState::Working);
    assert_eq!(
        headline.words,
        "rebuilding the index: 87,913 of about 16.5 million messages processed this run (0.5%) · 1 h 51 min to 4 h 18 min left"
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
/// is never below the work done and the share stays below 100%.
#[test]
fn a_shrinking_estimate_never_shows_less_than_the_work_done() {
    let daemon = crate::test_daemon::start("synthetic source");
    let status = status_of(&daemon);
    let cases = [
        (
            12_700_000,
            1,
            "12,700,000 of about 12.8 million messages processed this run (99%)",
        ),
        (
            12_400,
            50,
            "12,400 of about 13,000 messages processed this run (99%)",
        ),
        (3, 1, "3 of about 4 messages processed this run (75%)"),
        (
            0,
            9_000,
            "0 of about 9,000 messages processed this run (0.0%)",
        ),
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
    for row in &mut status.work {
        row.total = None;
        row.left_seconds = None;
    }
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
    status.work[0]
        .missing
        .push(Missing::counted(MissingKind::FilesReadAgain, 2, false));
    assert!(
        of(&status, [], 0)
            .words
            .contains("1 of 31,410 files parsed")
    );
    status.files.as_mut().unwrap().counting = true;
    assert_eq!(
        of(&status, [], 0).words,
        "rebuilding the index: 2 messages so far · not enough yet to say how long"
    );
    let store = status.store.as_mut().unwrap();
    store.last_summaries = store.totals.take();
    store.summaries_pending = 1;
    assert_eq!(
        of(&status, [], 0).words,
        "rebuilding the index: message counts pending · not enough yet to say how long"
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
    let headline = of(&status, [note.clone()], 0);
    assert_eq!(headline.state, HeadlineState::Problem);
    assert_eq!(
        headline.words,
        format!(
            "{denied} · rebuilding the index: 87,913 of about 16.5 million messages processed this run (0.5%) · 1 h 51 min to 4 h 18 min left"
        )
    );
    status.store.as_mut().unwrap().index_start = None;
    assert_eq!(of(&status, [note.clone()], 0).words, note);
    // With nothing left to do no fill is running, whatever an older
    // snapshot of the index still records.
    status.store.as_mut().unwrap().index_start = Some(IndexStart::TablesChanged);
    status.work = Vec::new();
    assert_eq!(of(&status, [note.clone()], 0).words, note);
}

#[test]
fn report_identity_and_cause_choose_the_lead_before_diagnostics_are_rendered() {
    use polylogue_model::Code;
    let daemon = crate::test_daemon::start("synthetic source");
    let mut status = rebuilding(status_of(&daemon), 87_913, 16_384_335);
    let subject = "source root /sample";
    for cause in [Cause::Environment, Cause::StoredData] {
        let transient = Failure::stated(subject, Cause::Transient, Code::Io, "retry later");
        let fault = Failure::stated(subject, cause, Code::Io, "changed wording");
        let again = Failure::stated(subject, cause, Code::Io, "different counters");
        for first in [true, false] {
            status.loop_status.last_report.errors = if first {
                vec![fault.clone(), transient.clone(), again.clone()]
            } else {
                vec![transient.clone(), fault.clone(), again.clone()]
            };
            status.loop_status.last_report.unreadable_roots =
                vec!["/sample".into(), "/sample/other".into()];
            let headline = of(&status, ["file count".into()], 0);
            assert_eq!(headline.state, HeadlineState::Problem);
            assert!(
                headline
                    .words
                    .starts_with("source root /sample: changed wording · rebuilding")
            );
            assert_eq!(headline.problems[0], fault.to_string());
            assert!(headline.problems.contains(&transient.to_string()));
            assert!(
                headline
                    .problems
                    .contains(&"/sample/other: cannot be read".to_string())
            );
            assert_eq!(headline.problems.len(), 4);
            let before = headline.words.clone();
            status.headline = headline;
            verified(&mut status, &["verification failed".into()], 0);
            assert_eq!(status.headline.words, before);
            assert!(status.headline.line.contains("(+4 more)"));
        }
    }
    // A transient diagnostic alone must not hide an unreadable root.
    status
        .loop_status
        .last_report
        .errors
        .retain(|failure| failure.cause == Cause::Transient);
    let headline = of(&status, [], 0);
    assert_eq!(headline.problems[0], "/sample: cannot be read");
}

#[test]
fn a_diagnostic_with_the_same_words_as_pending_figures_is_still_an_issue() {
    use crate::protocol::status::{FiguresFrom, NotReadSince};
    let daemon = crate::test_daemon::start("synthetic source");
    let mut status = status_of(&daemon);
    status.figures_from = FiguresFrom::NotReadYet {
        since: NotReadSince::Start,
    };
    let diagnostic = status.figures_from.words().unwrap().to_string();
    let headline = of(&status, [diagnostic.clone()], 0);
    assert_eq!(headline.state, HeadlineState::NotReadYet);
    assert_eq!(headline.problems, vec![diagnostic]);
}

/// While the full index is built beside the serving one, the headline says
/// how far that one is.
#[test]
fn an_index_built_beside_the_serving_one_leads_with_its_own_progress() {
    let daemon = crate::test_daemon::start("synthetic source");
    let words = |left_seconds| {
        daemon.daemon.status.update(|status| {
            status.second_index = Some(polylogue_engine::SecondIndex {
                parsed_bytes: 41_500,
                stored_bytes: 100_000,
                left_seconds,
            });
        });
        status_of(&daemon).headline.words
    };
    let progress = "building the full index beside the serving one: 41% of the stored bytes parsed";
    assert_eq!(
        words(None),
        format!("{progress} · not enough yet to say how long")
    );
    assert_eq!(
        words(Some(2_100)),
        format!("{progress} · about 35 min left")
    );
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
    assert!(!status.caught_up);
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
