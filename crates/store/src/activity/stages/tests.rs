use super::*;

#[test]
fn units_keep_their_status_words() {
    assert_eq!(
        Unit::ALL.map(Unit::word),
        [
            "files", "bytes", "sessions", "texts", "messages", "records", "indexes"
        ]
    );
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
}

#[test]
fn status_keeps_one_failure_with_the_stages_start_and_duration() {
    let name = "recomputing sample entries";
    let stage = StageHandle::start(name);
    let worker = stage.clone();
    stage.fail("input unavailable");
    worker.finish();
    drop(stage);
    let finished = stages().into_iter().find(|row| row.name == name).unwrap();
    assert!(finished.failed && finished.ended.is_some());
    let records = crate::log::recent(crate::log::KEPT);
    let failures = records
        .iter()
        .filter(|r| r.priority == crate::log::Priority::Error && r.text.contains(name))
        .collect::<Vec<_>>();
    assert_eq!(failures.len(), 1);
    let text = &failures[0].text;
    assert!(text.contains("failed after") && text.contains("input unavailable"));
    assert!(text.contains(&finished.started.unwrap().to_string()));
}
