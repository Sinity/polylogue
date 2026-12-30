use super::*;

#[test]
fn histogram_survives_eviction_and_separates_failures() {
    let mut flight = Flight::default();
    for i in 0..100 {
        let (outcome, wall_us) = if i == 99 {
            ("failed", u64::MAX)
        } else {
            ("ok", 1024)
        };
        let id = observe(&mut flight, ("rows", "mcp"), outcome, wall_us, true).unwrap();
        retain(
            &mut flight.samples,
            Sample {
                id,
                operation: "rows".into(),
                outcome: outcome.into(),
                wall_us,
                ..Default::default()
            },
            KEEP,
        );
    }
    assert_eq!(flight.latency[0].buckets[10], 99);
    assert_eq!(flight.latency[1].buckets[31], 1);
    assert_eq!(flight.samples.len(), 64);
    assert_eq!(flight.samples.front().unwrap().id, 37);
    assert_eq!(flight.samples.back().unwrap().outcome, "failed");
}

#[test]
fn the_baseline_samples_one_in_sixteen_and_keeps_exceptions() {
    let mut flight = Flight::default();
    let ids = (0..32)
        .filter_map(|_| observe(&mut flight, ("status", "cli"), "ok", 1, false))
        .collect::<Vec<_>>();
    assert_eq!(ids, [1, 17]);
    assert_eq!(
        observe(&mut flight, ("rows", "cli"), "unsent", 3, false),
        Some(33)
    );
    assert_eq!(
        observe(&mut flight, ("rows", "cli"), "ok", 500_000, true),
        Some(34)
    );
}

/// Compare a cheap synchronous handler at each level of recording, in both
/// orders. This is diagnostic output, not a timing assertion on the host
/// running the tests.
#[test]
fn dispatcher_accounting_cost() {
    use std::hint::black_box;
    let limit = ReadLimit::without_deadline(Default::default());
    limit.scope(|| ReadLimit::set_stage("page"));
    let timing = (limit, Duration::from_secs(1));
    let levels = [
        Collection::Off,
        Collection::Counters,
        Collection::Samples,
        Collection::Triggered,
    ];
    for level in levels.into_iter().chain(levels.into_iter().rev()) {
        collect(level);
        let before = snapshot();
        let start = Instant::now();
        for _ in 0..10_000 {
            let mut request = Request::start(Channel::Cli);
            request.run("rows", || black_box(timing.0.sqlite_steps()));
            request.finish("rows", "ok", Some(&timing));
        }
        let each = start.elapsed().as_nanos() / 10_000;
        eprintln!("flight level={level:?} ns/request={each}");
        let after = snapshot();
        let counted = after.completed - before.completed;
        assert_eq!(counted, if level == Collection::Off { 0 } else { 10_000 });
        let sampled = after.samples != before.samples;
        assert_eq!(sampled, level >= Collection::Samples, "{level:?}");
        assert!(after.captures.is_empty());
    }
}

/// A read of no work that misses its budget of nothing.
fn slow_request() {
    let mut request = Request::start(Channel::Cli);
    let limit = request.run("rows", || ReadLimit::without_deadline(Default::default()));
    request.finish("rows", "ok", Some(&(limit, Duration::ZERO)));
}

#[test]
fn a_slow_request_has_the_next_of_its_kind_captured_without_its_words() {
    use crate::test_daemon::Call;
    use serde_json::json;
    let service = crate::test_daemon::start("privateword in a synthetic capture");
    let read = || {
        let reply = Call::new("rows", json!({"selection":"privateword"})).answer(&service.daemon);
        assert!(reply.value().is_some(), "{reply:?}");
    };
    collect(Collection::Triggered);
    read();
    assert!(snapshot().captures.is_empty());
    let channel = snapshot().latency[0].channel.clone();
    let channel = Channel::from_name(&channel).unwrap().as_str();
    RECORDER.locked().due.insert(("rows", channel), 1);
    read();
    let flight = snapshot();
    assert_eq!(flight.captures.len(), 1);
    let capture = &flight.captures[0];
    assert_eq!(
        (capture.trigger, capture.sample.operation.as_str()),
        (1, "rows")
    );
    assert!(
        flight
            .samples
            .iter()
            .any(|sample| sample.id == capture.sample.id)
    );
    assert!(
        capture
            .statements
            .iter()
            .any(|row| row.steps > 0 && row.sql.starts_with("SELECT"))
    );
    for row in &capture.statements {
        assert!(!row.sql.contains('\''), "a literal in {}", row.sql);
    }
    assert!(
        !serde_json::to_string(&flight)
            .unwrap()
            .contains("privateword")
    );
}

#[test]
fn a_missed_budget_asks_for_one_capture_and_a_second_waits() {
    collect(Collection::Triggered);
    slow_request();
    assert!(snapshot().captures.is_empty());
    slow_request();
    let flight = snapshot();
    assert_eq!((flight.captures.len(), flight.captures[0].trigger), (1, 1));
    assert_eq!(flight.captures[0].sample.id, 2);
    // The next comes too soon after it.
    slow_request();
    let flight = snapshot();
    assert_eq!((flight.captures.len(), flight.captures_refused), (1, 1));
}

#[test]
fn no_level_below_triggered_captures() {
    collect(Collection::Samples);
    for _ in 0..3 {
        slow_request();
    }
    let flight = snapshot();
    assert_eq!((flight.samples.len(), flight.captures.len()), (3, 0));
}

#[test]
fn captures_wait_their_turn_and_the_oldest_leave_first() {
    let mut recorder = Recorder::default();
    let start = Instant::now();
    let kind = ("rows", "cli");
    assert_eq!(recorder.due_now(kind, start), None);
    recorder.due.insert(kind, 7);
    recorder.due.insert(("status", "cli"), 8);
    assert_eq!(recorder.due_now(kind, start), Some(7));
    assert_eq!(recorder.due_now(("status", "cli"), start), None);
    assert_eq!(recorder.flight.captures_refused, 1);
    let later = start + CAPTURE_GAP;
    assert_eq!(recorder.due_now(("status", "cli"), later), Some(8));

    let kept = &mut recorder.flight.captures;
    for trigger in 0..20 {
        retain(
            kept,
            capture(&Sample::default(), trigger, (Vec::new(), 0)),
            KEEP_CAPTURES,
        );
    }
    assert_eq!((kept.len(), kept[0].trigger), (KEEP_CAPTURES, 4));
}

#[test]
fn detailed_status_links_completed_reads_without_their_arguments() {
    use crate::test_daemon::Call;
    use serde_json::json;
    let service = crate::test_daemon::start("synthetic capture");
    let daemon = &service.daemon;
    let plain = Call::new("status", json!({})).answer(daemon);
    assert!(plain.value().unwrap()["flight"].is_null());
    let before = snapshot().completed;
    for _ in 0..16 {
        let reply = Call::new("rows", json!({"selection":"syntheticneedle"})).answer(daemon);
        assert!(reply.value().is_some(), "{reply:?}");
    }
    let detailed = Call::new("status", json!({"details":true})).answer(daemon);
    let flight = &detailed.value().unwrap()["flight"];
    assert!(!flight.to_string().contains("syntheticneedle"));
    let observed: Flight = serde_json::from_value(flight.clone()).unwrap();
    assert!(observed.completed >= before + 16);
    assert!(observed.latency.iter().any(|row| row.operation == "rows"));
    assert!(
        observed
            .samples
            .iter()
            .any(|s| s.operation == "rows" && !s.intervals_us.is_empty())
    );
    eprintln!("synthetic flight={flight}");
}
