use super::*;

use crate::daemon::handler::{Policy, ReadTimeLimit, within_limit};
use crate::test_daemon;
use std::time::{Duration, Instant};

fn outcome(degraded: bool) -> ReadOutcome {
    ReadOutcome {
        degraded,
        failed: false,
        deadline: false,
        budget: Duration::from_secs(1),
    }
}

#[test]
fn completed_read_diagnostics_keep_stages_and_hide_caller_text() {
    let limit = ReadLimit::without_deadline(Default::default());
    let stages = [
        "read resolve",
        "read composition",
        "read message selection",
        "read header",
        "read page entries",
        "read coverage",
        "read connection checkout",
        "opening read snapshot",
        "query history acknowledgement",
    ];
    limit.scope(|| {
        for stage in stages {
            ReadLimit::set_stage(stage);
        }
        ReadLimit::set_stage("query preparation");
        ReadLimit::during_stage("query start acknowledgement", || Ok::<_, ()>(())).unwrap();
        assert_eq!(limit.stage(), Some("query preparation"));
        ReadLimit::set_stage("page");
    });
    let identifier = "caller text that must stay private";
    assert!(
        read_record(
            Duration::from_millis(999),
            "rows",
            identifier,
            outcome(false),
            &limit
        )
        .is_none()
    );
    let line = read_record(
        Duration::from_secs(2),
        "rows",
        identifier,
        outcome(true),
        &limit,
    )
    .unwrap();
    assert!(line.starts_with("slow read rows ("));
    assert!(line.contains("degraded in 2000.0 ms, 0 SQLite steps"));
    for stage in stages {
        assert!(line.contains(stage), "missing {stage} in {line}");
    }
    assert_eq!(line.matches("query preparation").count(), 1);
    assert!(line.contains("query start acknowledgement"));
    assert!(line.contains("page"));
    assert!(!line.contains(identifier));
}

/// A slow read is kept for status with the stage times its journal line
/// prints, and a burst keeps only the most recent.
#[test]
fn slow_reads_reach_status_with_the_journal_stage_times_and_stay_bounded() {
    let limit = ReadLimit::without_deadline(Default::default());
    limit.scope(|| {
        ReadLimit::set_stage("read resolve");
        std::thread::sleep(Duration::from_millis(5));
        ReadLimit::set_stage("page");
        std::thread::sleep(Duration::from_millis(2));
    });
    let line = read_record(
        Duration::from_millis(1500),
        "kept read",
        "request one",
        outcome(false),
        &limit,
    )
    .unwrap();
    let kept = slow_reads();
    let read = kept
        .iter()
        .rev()
        .find(|read| read.operation == "kept read")
        .unwrap();
    assert_eq!(read.milliseconds, 1500.0);
    // Longest first; a loaded machine can stretch either sleep.
    assert!(
        read.stages
            .is_sorted_by(|a, b| a.milliseconds >= b.milliseconds)
    );
    let mut stages: Vec<_> = read.stages.iter().map(|s| s.stage.as_str()).collect();
    stages.sort_unstable();
    assert_eq!(stages, ["page", "read resolve"]);
    for stage in &read.stages {
        let printed = format!("{} {:.1} ms", stage.stage, stage.milliseconds);
        assert!(line.contains(&printed), "{printed} not in {line}");
    }
    assert!(line.ends_with(&read.summary()) || line.contains(&read.summary()));
    // A read under a second is not kept.
    read_record(
        Duration::from_millis(10),
        "fast read",
        "request two",
        outcome(false),
        &limit,
    );
    assert!(
        slow_reads()
            .iter()
            .all(|read| read.operation != "fast read")
    );
    for n in 0..SLOW_READS_KEPT + 10 {
        read_record(
            Duration::from_secs(2),
            &format!("burst {n}"),
            "burst",
            ReadOutcome {
                failed: true,
                deadline: true,
                ..outcome(false)
            },
            &limit,
        );
    }
    let kept = slow_reads();
    assert_eq!(kept.len(), SLOW_READS_KEPT);
    assert!(kept.iter().all(|read| read.failed));
    assert_eq!(
        kept.last().unwrap().operation,
        format!("burst {}", SLOW_READS_KEPT + 9)
    );
    assert_eq!(kept.first().unwrap().operation, "burst 10");
}

#[test]
fn history_acknowledgement_after_a_deadline_keeps_the_phase_that_stopped() {
    let limit = ReadLimit::new(Duration::ZERO, Default::default());
    limit.scope(|| {
        ReadLimit::set_stage("vector wait");
        assert_eq!(
            ReadLimit::during_stage("query outcome acknowledgement", || Ok::<_, ()>("committed")),
            Ok("committed")
        );
        assert_eq!(limit.stage(), Some("vector wait"));
    });
}

/// How the daemon treats this call before it runs.
fn policy(call: &test_daemon::Call) -> Policy {
    crate::daemon::handler::policy(
        crate::commands::command(&call.request.operation).unwrap(),
        &call.request.arguments,
        call.caller.channel(),
    )
    .unwrap()
}

pub(crate) const SLOW: &str = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<2000000000) SELECT count(*) FROM n";

#[test]
fn background_readers_keep_their_busy_wait() {
    let daemon = test_daemon::start("background reader");
    assert!(ReadLimit::current().is_none());
    let reader = daemon.daemon.reads.reader().unwrap();
    let rows = reader
        .query("SELECT timeout FROM pragma_busy_timeout", &[])
        .unwrap();
    assert_eq!(rows[0]["timeout"], 30000);
}

#[test]
fn slow_read_returns_a_typed_deadline_with_unknown_count() {
    let daemon = test_daemon::start("synthetic deadline");
    let limit = ReadLimit::new(Duration::from_millis(50), Default::default());
    let response = crate::test_daemon::Call::new("dev sql", serde_json::json!({"statement": SLOW}))
        .within(&limit.clone())
        .answer(&daemon.daemon);
    let command_surface::Answer {
        outcome: command_surface::Outcome::Error(error),
        envelope: command_surface::Envelope { notes, .. },
        ..
    } = &response
    else {
        panic!("expected a deadline refusal");
    };
    assert_eq!(error.code.as_deref(), Some("deadline_exceeded"));
    assert!(error.retryable);
    let [note, checkout, snapshot] = notes.as_slice() else {
        panic!("the refusal and two reader timings are expected: {notes:?}")
    };
    assert!(checkout.starts_with("read connection checkout took ") && checkout.ends_with(" ms"));
    assert!(snapshot.starts_with("opening read snapshot took ") && snapshot.ends_with(" ms"));
    let steps: u64 = note
        .strip_prefix("stopped during dev sql after ")
        .and_then(|rest| rest.split_once(' '))
        .and_then(|(steps, _)| steps.parse().ok())
        .unwrap_or_else(|| panic!("{note}"));
    assert!(steps > 0, "{note}");
    assert!(note.ends_with("rows scanned are unknown"), "{note}");
    assert_eq!(response.exit_code(), 7);
}

#[test]
fn expiry_at_completion_never_returns_a_partial_success() {
    let limit = ReadLimit::new(Duration::from_millis(10), Default::default());
    let response = within_limit(&limit, true, false, "status", &|| None, || {
        std::thread::sleep(Duration::from_millis(20));
        command_surface::Answer::ok(serde_json::json!({"count": 123}))
    });
    assert!(
        matches!(response, command_surface::Answer { outcome: command_surface::Outcome::Error(ref error), .. } if error.code.as_deref() == Some("deadline_exceeded"))
    );
}

#[test]
fn expired_requests_never_start_any_read_operation() {
    let daemon = test_daemon::start("synthetic limits");
    let requests = [
        crate::test_daemon::Call::new("status", serde_json::json!({})),
        crate::test_daemon::Call::new(
            "rows",
            serde_json::json!({"selection": "session:claude-code:s1", "steps":[{"verb":"read", "format":"json"}]}),
        )
        .cursor(Some("never-open-an-expired-request")),
        crate::test_daemon::Call::new(
            "rows",
            serde_json::json!({"selection": "session:claude-code:s1", "steps":[{"verb":"read", "format":"json"}]}),
        ),
        crate::test_daemon::Call::new("rows", serde_json::json!({"selection":"synthetic", "steps":[{"verb":"brief"}]}))
            .id("synthetic-context"),
        crate::test_daemon::Call::new(
            "rows",
            serde_json::json!({"selection": "sessions | measure usage"}),
        ),
        crate::test_daemon::Call::new(
            "internal complete",
            serde_json::json!({"text": "repo:", "position": 5}),
        ),
        crate::test_daemon::Call::new("rows", serde_json::json!({"selection": "sessions"})),
        crate::test_daemon::Call::new("dev sql", serde_json::json!({"statement": "SELECT 1"})),
    ];
    for request in requests {
        let limit = ReadLimit::new(Duration::ZERO, Default::default());
        assert!(
            matches!((request).within(&limit.clone()).answer(&daemon.daemon), command_surface::Answer { outcome: command_surface::Outcome::Error(ref error), .. } if error.code.as_deref() == Some("deadline_exceeded"))
        );
    }
}

#[test]
fn narrower_suggestions_preserve_quoted_pipes_and_pipeline_stages() {
    for (query, expected) in [
        ("sessions | count", "sessions where since:1d | count"),
        ("\"a|b\"", "(\"a|b\") since:1d"),
        (
            "messages where role:user OR role:assistant | count",
            "messages where (role:user OR role:assistant) since:1d | count",
        ),
    ] {
        assert_eq!(narrower(query).as_deref(), Some(expected));
    }
}

#[test]
fn write_requests_do_not_enter_a_read_scope_even_with_an_expired_cancelled_limit() {
    let limit = ReadLimit::new(Duration::ZERO, Default::default());
    limit.cancellation.cancel();
    for request in [
        crate::test_daemon::Call::new(
            "set",
            serde_json::json!({"key":"browser.actions", "value":"on"}),
        )
        .id("synthetic-keep"),
        crate::test_daemon::Call::new("embed", serde_json::json!({"yes":true})),
    ] {
        let policy = policy(&request);
        assert_eq!(
            policy.bound,
            ReadTimeLimit::None,
            "{}",
            request.request.operation
        );
        let response = within_limit(&limit, false, false, "write", &|| None, || {
            assert!(ReadLimit::current().is_none());
            command_surface::Answer::ok(serde_json::json!({"done": true}))
        });
        assert_eq!(
            crate::test_answers::ok(response),
            serde_json::json!({"done": true})
        );
    }
}

#[test]
fn streamed_read_has_no_default_deadline_and_explicit_deadlines_still_apply() {
    let call = test_daemon::Call::new(
        "rows",
        serde_json::json!({"selection":"sessions", "steps":[{"verb":"read", "delivery":"stream", "format":"json"}]}),
    );
    let policy = policy(&call);
    assert_eq!(policy.bound, ReadTimeLimit::CallerOnly);
    let row = crate::commands::command("rows").unwrap();
    let limit_for = |deadline, caller: &crate::operation::Caller| {
        crate::daemon::handler::limit(deadline, &policy, row.latency, caller)
    };
    let caller = call.caller.clone();
    assert!(
        limit_for(command_surface::Deadline::Default, &caller)
            .deadline()
            .is_none()
    );
    let left = limit_for(command_surface::Deadline::Milliseconds(5_000), &caller)
        .deadline()
        .unwrap()
        .saturating_duration_since(Instant::now());
    assert!(
        left <= Duration::from_secs(5) && left > Duration::from_secs(4),
        "{left:?}"
    );
    let outer = Instant::now();
    let bounded = crate::operation::Caller {
        outer_deadline: Some(outer),
        ..caller
    };
    let limit = limit_for(command_surface::Deadline::Milliseconds(5_000), &bounded);
    assert_eq!(limit.deadline(), Some(outer));
    let response = within_limit::<()>(&limit, true, false, "read", &|| None, || {
        panic!("expired streamed read started")
    });
    assert!(
        matches!(&response, command_surface::Answer { outcome: command_surface::Outcome::Error(error), envelope: command_surface::Envelope { notes, .. }, .. } if error.code.as_deref() == Some("deadline_exceeded") && notes[0].starts_with("stopped during read "))
    );
}

/// A line that sends or writes is not ended by the interactive read
/// deadline: under load its selection would otherwise run out before the
/// act is decided. A deadline its caller names still applies.
#[test]
fn a_line_that_acts_takes_only_its_callers_deadline() {
    for step in [
        serde_json::json!({"verb":"send", "text":"rebase first"}),
        serde_json::json!({"verb":"note", "text":"checked"}),
    ] {
        let call = test_daemon::Call::new(
            "rows",
            serde_json::json!({"selection":"session:claude-code:s1", "steps":[step]}),
        );
        let policy = policy(&call);
        assert!(policy.changes_archive, "{step}");
        assert_eq!(policy.bound, ReadTimeLimit::CallerOnly, "{step}");
        let row = crate::commands::command("rows").unwrap();
        let limit =
            |deadline| crate::daemon::handler::limit(deadline, &policy, row.latency, &call.caller);
        assert!(
            limit(command_surface::Deadline::Default)
                .deadline()
                .is_none()
        );
        assert!(
            limit(command_surface::Deadline::Milliseconds(5_000))
                .deadline()
                .is_some()
        );
    }
}

#[test]
fn other_read_requests_use_their_operation_name_in_refusals() {
    let daemon = test_daemon::start("synthetic refusal stage");
    let response = crate::test_daemon::Call::new("dev schema unread", serde_json::json!({}))
        .within(&ReadLimit::new(Duration::ZERO, Default::default()))
        .answer(&daemon.daemon);
    assert!(
        matches!(&response, command_surface::Answer { outcome: command_surface::Outcome::Error(error), envelope: command_surface::Envelope { notes, .. }, .. } if error.code.as_deref() == Some("deadline_exceeded") && notes[0].starts_with("stopped during dev schema unread ")),
        "{response:?}"
    );
}

#[test]
fn a_brief_is_a_read_with_the_whole_deadline() {
    let daemon = test_daemon::start("synthetic context deadline");
    let request = crate::test_daemon::Call::new(
        "rows",
        serde_json::json!({"selection":"session:claude-code:s1", "steps":[{"verb":"brief"}]}),
    )
    .id("synthetic-context")
    .channel(command_surface::Via::Mcp);
    let policy = policy(&request);
    // A brief writes nothing (agent-context.md#deliveries).
    assert!(!policy.changes_archive && policy.bound == ReadTimeLimit::Whole);
    let response = request
        .within(&ReadLimit::new(Duration::ZERO, Default::default()))
        .answer(&daemon.daemon);
    assert!(
        matches!(response, command_surface::Answer { outcome: command_surface::Outcome::Error(ref error), .. } if error.code.as_deref() == Some("deadline_exceeded"))
    );
}

#[test]
fn an_authored_write_commits_with_an_expired_read_deadline() {
    let daemon = test_daemon::start("authored write deadline independence");
    let id = polylogue_store::user_writes::new_request_id();
    let mut call = crate::test_daemon::Call::new(
        "set",
        serde_json::json!({"key":"browser.actions", "value":"on"}),
    )
    .id(id.clone().as_ref())
    .by_operator();
    // A pure write has no read deadline (docs/operations.md#writes-and-deadlines).
    call.request.deadline = command_surface::Deadline::Milliseconds(0);
    let response = call.answer(&daemon.daemon);
    crate::test_answers::ok(response);
    assert!(
        daemon
            .daemon
            .reads
            .reader()
            .unwrap()
            .user_request(&id)
            .unwrap()
            .is_some()
    );
}

#[test]
fn a_read_first_write_whose_deadline_passes_after_handoff_answers_its_write() {
    let limit = ReadLimit::new(Duration::from_millis(50), Default::default());
    let response = within_limit(&limit, true, false, "rows", &|| None, || {
        crate::daemon::handler::hand_over("write").expect("handed over in time");
        assert!(ReadLimit::current().is_none(), "the read phase ended");
        // The writer's commit outlasts the read deadline.
        std::thread::sleep(Duration::from_millis(100));
        command_surface::Answer::ok(serde_json::json!({"written": true}))
    });
    assert_eq!(
        crate::test_answers::ok(response),
        serde_json::json!({"written": true})
    );
}

#[test]
fn a_read_phase_that_has_run_out_refuses_the_handoff() {
    let limit = ReadLimit::new(Duration::ZERO, Default::default());
    limit.scope(|| {
        let failure = crate::daemon::handler::hand_over("write").unwrap_err();
        assert_eq!(failure.error.code.as_deref(), Some("deadline_exceeded"));
    });
}

#[test]
fn deadline_hint_not_repeating_existing_bound() {
    let limit = ReadLimit::new(Duration::ZERO, Default::default());
    limit.scope(|| ReadLimit::runs_program(false));
    for query in [
        "sessions where since:7d",
        "sessions where until:today",
        "sessions where (since:7d repo:morrow)",
        "sessions where last_active >= 2026-10-07",
        "messages where at < 2026-10-07",
        "sessions where last_active between 2026-10-01 and 2026-10-07",
        "messages where at in last week",
    ] {
        polylogue_query::parse(query).unwrap();
        assert_eq!(narrower(query), None, "{query}");
        let command_surface::Answer {
            outcome: command_surface::Outcome::Error(error),
            ..
        } = stopped_read::<()>(
            &polylogue_store::StoreError::ReadDeadlineExceeded,
            "page",
            Some(query),
            &limit,
        )
        else {
            panic!("expected a deadline refusal");
        };
        assert_eq!(error.suggestion(), None, "{query}");
        assert_eq!(
            error.hint.as_deref(),
            Some(
                "rerun without a deadline (`deadline: null`; `--deadline none` on the command line), or narrow to one session"
            ),
            "{query}"
        );
    }
}

#[test]
fn deadline_hint_uses_stopped_stage() {
    for stage in ["page", "similarity", "dev sql", "group"] {
        let limit = ReadLimit::new(Duration::ZERO, Default::default());
        limit.scope(|| {
            ReadLimit::runs_program(false);
            ReadLimit::set_stage(stage);
        });
        let command_surface::Answer {
            outcome: command_surface::Outcome::Error(error),
            envelope: command_surface::Envelope { notes, .. },
        } = stopped_read::<()>(
            &polylogue_store::StoreError::ReadDeadlineExceeded,
            "query",
            Some("sessions"),
            &limit,
        )
        else {
            panic!("expected a deadline refusal");
        };
        assert_eq!(
            notes[0],
            format!("stopped during {stage} after 0 SQLite steps; rows scanned are unknown")
        );
        let (suggestion, hint) = if matches!(stage, "page" | "similarity") {
            (
                Some(command_surface::Suggestion::Query(
                    "sessions where since:1d".into(),
                )),
                "restrict the query to a shorter time range or one session",
            )
        } else {
            (
                None,
                "rerun without a deadline (`deadline: null`; `--deadline none` on the command line), or narrow to one session",
            )
        };
        assert_eq!(error.suggestion(), suggestion.as_ref(), "{stage}");
        assert_eq!(error.hint.as_deref(), Some(hint), "{stage}");
    }
}

#[test]
fn context_deadline_hint_names_the_context_form() {
    for stage in [None, Some("page"), Some("similarity")] {
        let limit = ReadLimit::new(Duration::ZERO, Default::default());
        limit.scope(|| ReadLimit::runs_program(false));
        if let Some(stage) = stage {
            limit.scope(|| ReadLimit::set_stage(stage));
        }
        let command_surface::Answer {
            outcome: command_surface::Outcome::Error(error),
            ..
        } = stopped_read::<()>(
            &polylogue_store::StoreError::ReadDeadlineExceeded,
            "context",
            Some("sessions where synthetic"),
            &limit,
        )
        else {
            panic!("expected a deadline refusal");
        };
        assert_eq!(error.suggestion(), None, "{stage:?}");
        assert_eq!(
            error.hint.as_deref(),
            Some(
                "rerun without a deadline (`deadline: null`; `--deadline none` on the command line), or narrow to one session"
            ),
            "{stage:?}"
        );
    }
}

/// A request that ran a query ranking its rows is not offered again
/// without a deadline; one that ran only unranked queries, or none, is.
#[test]
fn only_a_request_that_ranked_nothing_may_lift_its_deadline() {
    let daemon = test_daemon::start("ranked deadline");
    let lifts = |selections: &[&str]| {
        let limit = ReadLimit::without_deadline(Default::default());
        limit.scope(|| {
            let reader = daemon.daemon.reads.reader().unwrap();
            let options = polylogue_store::query::Options {
                clock: query_language::time::Clock::new(
                    jiff::Timestamp::from_millisecond(1_791_367_200_000).unwrap(),
                    query_language::time::DaySetting::new(
                        jiff::tz::TimeZone::UTC,
                        jiff::civil::Time::constant(4, 0, 0, 0),
                    )
                    .unwrap(),
                ),
                origins: vec!["claude-code".into()],
                page_size: Some(5),
                random_seed: None,
                embeddings: false,
                self_session: None,
                here: None,
                seen_marks_of: None,
                fields: vec![],
                conversation_session: None,
            };
            for selection in selections {
                let program = polylogue_store::query::compile(selection, &options).unwrap();
                reader.query_page(&program, None).unwrap();
            }
        });
        crate::daemon::handler::may_lift_deadline(&limit, !selections.is_empty())
    };
    assert!(lifts(&[]));
    // A request that was to run a query and stopped before lowering it
    // cannot tell whether its retry would rank.
    assert!(!crate::daemon::handler::may_lift_deadline(
        &ReadLimit::without_deadline(Default::default()),
        true
    ));
    assert!(lifts(&["sessions | sort by started"]));
    assert!(!lifts(&["messages where synthetic"]));
    assert!(!lifts(&[
        "sessions | sort by started",
        "messages where synthetic"
    ]));
}

/// A read that ran, or may run, a query ranking its rows is told to narrow,
/// never to rerun with `--deadline none` (docs/search.md, Scan).
#[test]
fn a_ranked_or_unknown_query_is_not_told_to_lift_its_deadline() {
    for ranked in [Some(true), None] {
        let limit = ReadLimit::new(Duration::ZERO, Default::default());
        if let Some(ranks) = ranked {
            limit.scope(|| ReadLimit::runs_program(ranks));
        }
        let command_surface::Answer {
            outcome: command_surface::Outcome::Error(error),
            ..
        } = stopped_read::<()>(
            &polylogue_store::StoreError::ReadDeadlineExceeded,
            "rows",
            Some("messages where synthetic since:1d"),
            &limit,
        )
        else {
            panic!("expected a deadline refusal");
        };
        assert_eq!(error.suggestion(), None, "{ranked:?}");
        assert_eq!(
            error.hint.as_deref(),
            Some("narrow to one session or a shorter time range"),
            "{ranked:?}"
        );
    }
}

/// With every reader held, a ranked listing expires waiting for one, before
/// its query is lowered: its refusal offers no request without a deadline.
/// A statement that runs no query, stopped the same way, is offered one.
#[test]
fn a_query_that_expires_waiting_for_a_reader_is_not_offered_without_a_deadline() {
    let daemon = test_daemon::start("readers busy deadline");
    let readers = daemon.daemon.reads.max_readers() + 1;
    let (taken, held) = std::sync::mpsc::channel();
    let releases: Vec<_> = (0..readers)
        .map(|_| {
            let daemon = std::sync::Arc::clone(&daemon.daemon);
            let taken = taken.clone();
            let (release, released) = std::sync::mpsc::channel::<()>();
            std::thread::spawn(move || {
                let limit = ReadLimit::without_deadline(Default::default());
                let _reader = daemon
                    .reads
                    .checkout(polylogue_store::ConnectionClass::Interactive, &limit)
                    .unwrap();
                taken.send(()).unwrap();
                released
                    .recv()
                    .expect_err("dropping the sender releases the reader");
            });
            release
        })
        .collect();
    for _ in 0..readers {
        held.recv_timeout(Duration::from_secs(10))
            .expect("every reader is held");
    }
    let call = |operation: &str, arguments: serde_json::Value| {
        let request = command_surface::Request {
            deadline: command_surface::Deadline::Milliseconds(200),
            ..command_surface::RunnableRequest::new(
                operation,
                arguments,
                polylogue_store::user_writes::new_request_id(),
            )
        };
        crate::client::call(&daemon.daemon.address().socket, &request).unwrap()
    };
    let offers = |answer: &command_surface::Answer<serde_json::Value>| {
        assert_eq!(
            answer.failure().and_then(|failure| failure.code.as_deref()),
            Some("deadline_exceeded"),
            "{answer:?}"
        );
        answer
            .envelope
            .next
            .iter()
            .any(|next| next.label == "complete without a deadline")
    };
    let ranked = call(
        "rows",
        serde_json::json!({"selection": "messages where synthetic"}),
    );
    let statement = call("dev sql", serde_json::json!({"statement": "SELECT 1 AS n"}));
    drop(releases);
    assert!(!offers(&ranked), "{ranked:?}");
    assert_ne!(
        ranked.failure().and_then(|failure| failure.hint.as_deref()),
        Some(
            "rerun without a deadline (`deadline: null`; `--deadline none` on the command line), or narrow to one session"
        ),
        "{ranked:?}"
    );
    assert!(offers(&statement), "{statement:?}");
}

#[test]
fn a_query_of_one_session_is_not_told_to_name_one() {
    for (query, one) in [
        (
            "files where session:claude-code:a (writes > 0 OR edits > 0)",
            true,
        ),
        ("files where session.id:claude-code:a", true),
        ("files where writes > 0", false),
        ("files where session:claude-code:a OR writes > 0", false),
    ] {
        for ranks in [false, true] {
            let limit = ReadLimit::new(Duration::ZERO, Default::default());
            limit.scope(|| ReadLimit::runs_program(ranks));
            let command_surface::Answer {
                outcome: command_surface::Outcome::Error(error),
                ..
            } = stopped_read::<()>(
                &polylogue_store::StoreError::ReadDeadlineExceeded,
                "group",
                Some(query),
                &limit,
            )
            else {
                panic!("expected a deadline refusal");
            };
            let hint = error.hint.unwrap();
            assert_eq!(hint.contains("one session"), !one, "{query}: {hint}");
        }
    }
}
