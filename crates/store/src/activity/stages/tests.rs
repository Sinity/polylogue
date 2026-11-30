use super::*;

/// A stage counted every ten seconds through `seconds`, with `done(at)`
/// units done by each sample, of `total`.
fn sampled(start: Instant, seconds: u64, total: u64, done: impl Fn(u64) -> u64) -> State {
    let mut state = State::new("parsing stored files".into());
    state.total = Some(total);
    for at in (0..=seconds).step_by(10) {
        state.done = done(at);
        state
            .samples
            .push_back((start + Duration::from_secs(at), state.done));
    }
    state
}

fn at(start: Instant, seconds: u64) -> Instant {
    start + Duration::from_secs(seconds)
}

const MB: u64 = 1_000_000;

#[test]
fn units_keep_their_status_words() {
    assert_eq!(
        Unit::ALL.map(Unit::word),
        ["files", "bytes", "sessions", "texts", "records", "indexes"]
    );
}

#[test]
fn under_a_minute_of_samples_gives_a_rate_and_no_estimate() {
    let start = Instant::now();
    let state = sampled(start, 50, 10 * MB, |at| at * 1_000);
    assert_eq!(rate(&state, at(start, 50)), Some((1_000., 50.)));
    assert_eq!(recent_estimate(&state, at(start, 50), 10 * MB), None);
}

#[test]
fn a_zero_rate_gives_no_estimate() {
    let start = Instant::now();
    let state = sampled(start, 120, 10 * MB, |_| 3 * MB);
    assert_eq!(rate(&state, at(start, 120)).map(|(rate, _)| rate), Some(0.));
    assert_eq!(recent_estimate(&state, at(start, 120), 7 * MB), None);
}

#[test]
fn a_steady_rate_over_the_last_five_minutes_gives_one_figure() {
    let start = Instant::now();
    // 1 kB/s for five minutes, then 3 kB/s.
    let done = |at: u64| {
        if at <= 300 {
            at * 1_000
        } else {
            300_000 + (at - 300) * 3_000
        }
    };
    let state = sampled(start, 600, 10 * MB, done);
    assert_eq!(rate(&state, at(start, 600)), Some((3_000., 300.)));
    // 10 MB less the 1.2 MB done, at 3 kB/s.
    assert_eq!(
        recent_estimate(&state, at(start, 600), 10 * MB - 1_200_000),
        Some([2_934, 2_934])
    );
}

/// Pull request #7569's rule: both halves positive but more than a fifth
/// apart give the times at the faster and the slower rate.
#[test]
fn positive_rates_that_vary_give_a_range() {
    let start = Instant::now();
    // 1 kB/s for the first half of the five minutes, 3 kB/s for the second.
    let done = |at: u64| {
        if at <= 150 {
            at * 1_000
        } else {
            150_000 + (at - 150) * 3_000
        }
    };
    let state = sampled(start, 300, 10 * MB, done);
    assert_eq!(
        rate(&state, at(start, 300)).map(|(rate, _)| rate),
        Some(2_000.)
    );
    assert_eq!(
        recent_estimate(&state, at(start, 300), 10 * MB - 600_000),
        Some([3_134, 9_400])
    );
}

#[test]
fn a_stalled_half_gives_no_finite_range() {
    let start = Instant::now();
    let state = sampled(start, 300, 10 * MB, |at| at.min(150) * 1_000);
    assert_eq!(
        recent_estimate(&state, at(start, 300), 10 * MB - 150_000),
        None
    );
}

#[test]
fn earlier_runs_estimate_a_stage_without_a_recent_rate() {
    let run = |seconds: f64, ended_at| StageRun {
        name: "computing session details".into(),
        unit: Unit::Sessions,
        done: 1_000,
        seconds,
        ended_at,
    };
    // Two runs within a fifth of each other: one figure, the median.
    let close = [run(100., 1), run(110., 2)];
    assert_eq!(
        earlier_estimate("computing session details", &close, Some(500)),
        Some([55, 55])
    );
    // Apart: the range of their rates applied to what is left.
    let apart = [run(100., 1), run(300., 2)];
    assert_eq!(
        earlier_estimate("computing session details", &apart, Some(500)),
        Some([50, 150])
    );
    // A stage to come takes their durations.
    assert_eq!(
        earlier_estimate("computing session details", &apart, None),
        Some([100, 300])
    );
    assert_eq!(earlier_estimate("filling search", &apart, Some(500)), None);
}

#[test]
fn a_handle_reports_its_children_and_the_ones_to_come() {
    let stage = StageHandle::start("opening (test)");
    stage.plan(&["opening the index", "starting the writer"]);
    let child = stage.child("opening the index").unit(Unit::Files);
    child.total(10);
    child.add(4);
    let reported = stages()
        .into_iter()
        .find(|reported| reported.name == "opening (test)")
        .expect("a running top-level stage is listed");
    let names: Vec<&str> = reported.children.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["opening the index", "starting the writer"]);
    assert_eq!(reported.children[0].done, 4);
    assert_eq!(reported.children[0].total, Some(10));
    assert_eq!(reported.children[1].started, None);
    // An uncounted parent names a phase but cannot tell when progress stopped.
    let checked_at = reported.children[0].last_progress.unwrap().unix_ms() + 600_000;
    assert_eq!(reported.seconds_without_progress(checked_at), None);
    assert_eq!(
        reported.children[0].seconds_without_progress(checked_at),
        Some(600.)
    );
    child.finish();
    stage.finish();
    let runs = take_finished_runs();
    assert!(
        runs.iter()
            .any(|run| run.name == "opening the index" && run.done == 4)
    );
}
