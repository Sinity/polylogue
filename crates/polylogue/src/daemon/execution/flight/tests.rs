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
        let id = observe(&mut flight, "rows", outcome, wall_us, true).unwrap();
        retain(
            &mut flight,
            Sample {
                id,
                operation: "rows".into(),
                outcome: outcome.into(),
                wall_us,
                ..Default::default()
            },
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
        .filter_map(|_| observe(&mut flight, "status", "ok", 1, false))
        .collect::<Vec<_>>();
    assert_eq!(ids, [1, 17]);
    assert_eq!(observe(&mut flight, "rows", "unsent", 3, false), Some(33));
    assert_eq!(observe(&mut flight, "rows", "ok", 500_000, true), Some(34));
}

/// Compare a cheap synchronous handler with and without recording. This is
/// diagnostic output, not a timing assertion on the host running the tests.
#[test]
fn dispatcher_accounting_cost() {
    use std::hint::black_box;
    let limit = ReadLimit::without_deadline(Default::default());
    limit.scope(|| ReadLimit::set_stage("page"));
    let timing = (limit, Duration::from_secs(1));
    let before = snapshot().completed;
    for enabled in [false, true, true, false] {
        let start = Instant::now();
        for _ in 0..10_000 {
            let request = enabled.then(Request::start);
            black_box(timing.0.sqlite_steps());
            if let Some(request) = request {
                request.finish("rows", "ok", Some(&timing));
            }
        }
        eprintln!(
            "flight enabled={enabled} ns/request={}",
            start.elapsed().as_nanos() / 10_000
        );
    }
    let final_state = snapshot();
    assert!(final_state.completed >= before + 20_000);
    assert_eq!(final_state.samples.len(), KEEP);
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
