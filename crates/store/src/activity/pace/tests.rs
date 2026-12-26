use super::*;

/// The rate at `now` seconds of a count sampled every `every` seconds
/// through `through`.
fn rate(through: u64, every: u64, now: u64, count: impl Fn(u64) -> Count) -> Option<Rate> {
    let start = Instant::now();
    let mut pace = Pace::default();
    for at in (0..=through).step_by(every as usize) {
        pace.record(start + Duration::from_secs(at), count(at));
    }
    pace.rate(start + Duration::from_secs(now), count(through))
}

fn left(rate: Option<Rate>, left: f64) -> Option<[u64; 2]> {
    rate.expect("a rate").time_left(left, None)
}

#[test]
fn under_a_minute_of_samples_gives_a_rate_and_no_estimate() {
    assert_eq!(rate(0, 10, 0, |_| Count::done(0.)), None);
    let short = rate(50, 10, 50, |at| Count::done(at as f64 * 1_000.));
    let measured = short.expect("a rate");
    assert_eq!((measured.per_second, measured.seconds), (1_000., 50.));
    assert_eq!(left(short, 1e7), None);
}

#[test]
fn only_the_last_five_minutes_count() {
    // 1,000 a second for five minutes, then 3,000.
    let done = |at: u64| at as f64 * 1_000. + at.saturating_sub(300) as f64 * 2_000.;
    let measured = rate(600, 10, 600, |at| Count::done(done(at)));
    let rate = measured.expect("a rate");
    assert_eq!((rate.per_second, rate.seconds), (3_000., 300.));
    assert_eq!(left(measured, 8_800_000.), Some([2_934, 2_934]));
}

#[test]
fn rates_further_apart_than_a_fifth_give_a_range() {
    // 10 a second for 200 s, then 5.
    let done = |at: u64| at as f64 * 10. - at.saturating_sub(200) as f64 * 5.;
    let measured = rate(300, 10, 300, |at| Count::done(done(at)));
    assert_eq!(left(measured, 6_000.), Some([600, 1_200]));
    // Within a fifth it is one figure, at the whole span's rate.
    let done = |at: u64| at as f64 * 10. - at.saturating_sub(200) as f64;
    let measured = rate(300, 10, 300, |at| Count::done(done(at)));
    assert_eq!(left(measured, 2_895.), Some([300, 300]));
    // More than twofold apart a range would say too little.
    let done = |at: u64| at as f64 * 10. - at.saturating_sub(200) as f64 * 6.;
    let measured = rate(300, 10, 300, |at| Count::done(done(at)));
    assert_eq!(left(measured, 6_000.), None);
}

#[test]
fn a_third_without_progress_gives_no_estimate() {
    // Nothing in the last half, nothing in the first two thirds, and work
    // known only by one sample after a long silence.
    let stalled = rate(300, 10, 300, |at| Count::done(at.min(150) as f64));
    let burst = rate(
        300,
        10,
        300,
        |at| Count::done(at.saturating_sub(210) as f64),
    );
    let silent = rate(300, 290, 300, |at| Count::done(at as f64));
    for measured in [stalled, burst, silent] {
        assert!(measured.unwrap().per_second > 0.);
        assert_eq!(left(measured, 100.), None);
    }
}

#[test]
fn a_count_that_stopped_has_a_rate_of_zero_since_its_last_sample() {
    let stopped = rate(120, 10, 1_000, |at| Count::done(at as f64)).unwrap();
    assert_eq!((stopped.per_second, stopped.seconds), (0., 880.));
    assert!(!stopped.draining);
    assert_eq!(stopped.time_left(10., Some(5.)), None);
}

#[test]
fn a_queue_that_grows_gives_no_estimate_whatever_is_done() {
    let count = |grows: bool| {
        move |at: u64| Count {
            done: at as f64,
            queue: Some(if grows { 1_000 + at } else { 1_000 - at }),
        }
    };
    assert_eq!(left(rate(300, 10, 300, count(true)), 300.), None);
    assert_eq!(
        left(rate(300, 10, 300, count(false)), 300.),
        Some([300, 300])
    );
}

#[test]
fn a_rate_over_a_longer_run_widens_the_range_or_stands_alone() {
    let steady = rate(300, 10, 300, |at| Count::done(at as f64 * 10.)).unwrap();
    assert_eq!(steady.time_left(6_000., Some(5.)), Some([600, 1_200]));
    assert_eq!(steady.time_left(6_000., Some(10.)), Some([600, 600]));
    let burst = rate(
        300,
        10,
        300,
        |at| Count::done(at.saturating_sub(210) as f64),
    )
    .unwrap();
    assert_eq!(burst.time_left(6_000., Some(5.)), Some([1_200, 1_200]));
}
