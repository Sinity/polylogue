use super::*;
use polylogue_model::{Cause, Code};
use polylogue_store::log::{Priority, recent};
use std::time::Duration;

fn unreadable(message: &str) -> Failure {
    Failure::stated(
        "/home/op/a.jsonl",
        Cause::Environment,
        Code::Io,
        format!("read: {message}"),
    )
}

fn logged() -> Vec<(Priority, String)> {
    recent(usize::MAX)
        .into_iter()
        .map(|record| (record.priority, record.text))
        .collect()
}

#[test]
fn a_failure_is_logged_when_it_starts_and_when_it_ends_not_while_it_lasts() {
    let mut retries = Retries::default();
    // Its sentence differs every time; it is the same thing failing.
    for attempt in 0..10 {
        retries.failed(
            "a",
            unreadable(&format!("attempt {attempt}: permission denied")),
            None,
        );
    }
    // Another thing succeeding neither repeats nor ends it.
    retries.ended(&"b");
    assert_eq!(
        logged(),
        [(
            Priority::Warning,
            "/home/op/a.jsonl: read: attempt 0: permission denied (environment, io)".to_owned()
        )]
    );
    assert_eq!(
        retries.failures().cloned().collect::<Vec<_>>(),
        [unreadable("attempt 9: permission denied")],
        "status shows it as it last failed"
    );
    retries.ended(&"a");
    retries.ended(&"a");
    assert_eq!(
        logged()[1..],
        [(
            Priority::Info,
            "/home/op/a.jsonl: no longer failing (io)".to_owned()
        )]
    );
    assert!(retries.is_empty());
}

#[test]
fn a_retry_is_due_once_at_its_time_and_stays_failing_until_it_ends() {
    let mut retries = Retries::default();
    let now = Instant::now();
    retries.failed("soon", unreadable("busy"), Some(now));
    retries.failed(
        "later",
        unreadable("busy"),
        Some(now + Duration::from_secs(60)),
    );
    retries.failed("on change", unreadable("not a transcript"), None);
    assert_eq!(retries.next(), Some(now));
    assert_eq!(retries.due(now), ["soon"]);
    assert_eq!(retries.due(now), [""; 0], "its retry is under way");
    assert!(retries.keys().any(|about| *about == "soon"));
    assert_eq!(retries.next(), Some(now + Duration::from_secs(60)));
    retries.ended(&"soon");
    assert_eq!(
        retries.keys().copied().collect::<Vec<_>>(),
        ["later", "on change"]
    );
}
