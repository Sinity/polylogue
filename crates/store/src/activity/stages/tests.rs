use super::*;

#[test]
fn units_keep_their_status_words() {
    assert_eq!(
        Unit::ALL.map(Unit::word),
        ["files", "bytes", "sessions", "texts", "records", "indexes"]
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
