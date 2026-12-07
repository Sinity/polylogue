//! The logical day comes from the operation context.
use super::*;
#[test]
fn executions_keep_their_explicit_day_in_the_resolved_context() {
    let archive = morrow();
    let mut request = ask("since:2026-10-05");
    std::sync::Arc::make_mut(&mut request.context).clock.day =
        fixture_clock(0, "Pacific/Kiritimati", 0).day;
    let result = run_q(&archive, request).unwrap();
    assert_eq!(
        result["resolved"]["context"]["clock"]["day"],
        json!({"zone":"Pacific/Kiritimati","start":"00:00:00"})
    );
}
