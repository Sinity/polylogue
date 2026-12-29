use super::*;

fn search(rows: Value, outcome: &str, next: Option<&str>) -> Call {
    Call::from_reply(
        &["search".into()],
        daemon::Reply {
            code: Some(if outcome == "degraded" { 5 } else { 0 }),
            value: Some(json!({
                "outcome": outcome,
                "value": {"rows": rows, "next": next, "request_id": next},
                "next": [{"cursor": next}],
            })),
            seconds: 0.01,
            error: String::new(),
        },
    )
}

#[test]
fn reader_checks_warm_hits_outcomes_and_continuation_presence() {
    let mut expected = None;
    let hit = |token| search(json!(["A"]), "ok", Some(token));
    assert!(check_answers(&mut expected, "base", &[hit("first"), hit("second")]).is_empty());
    let missing_followup = Call::from_reply(
        &["search".into()],
        daemon::Reply {
            code: Some(0),
            value: Some(json!({"outcome":"ok","value":{"rows":["A"],"next":"page"}})),
            seconds: 0.01,
            error: String::new(),
        },
    );
    let calls = [
        hit("other"),
        search(json!([]), "ok", Some("next")),
        search(json!(["A"]), "degraded", Some("next")),
        search(json!(["A"]), "ok", None),
        missing_followup,
    ];
    let problems = check_answers(&mut expected, "candidate", &calls);
    assert_eq!(problems.len(), 4);
    assert!(problems[0].contains("candidate request 2") && problems[0].contains("/rows"));
    assert!(problems[1].contains("/outcome"));
    assert!(problems[2].contains("/value/next"));
    assert!(problems[3].contains("/next"));
}

#[test]
fn reader_mismatch_disqualifies_both_saved_sides_even_if_marked_completed() {
    let dir = tempfile::tempdir().unwrap();
    for warm in [false, true] {
        let mut expected = None;
        let hit = || search(json!(["A"]), "ok", None);
        let miss = search(json!([]), "ok", None);
        assert!(check_answers(&mut expected, "a", &[hit(), hit()]).is_empty());
        let calls = if warm { [hit(), miss] } else { [miss, hit()] };
        let differences = check_answers(&mut expected, "b", &calls);
        assert_eq!(differences.len(), 1);
        let saved = |side: &str| {
            let mut figures = Figures::default();
            figures.work("search.warm_sqlite_steps", Some(42.0));
            let path = Results {
                workload: "readers",
                run: format!("{side}-{warm}"),
                binary: json!({}),
                sample: json!({}),
                conditions: json!({}),
                outcome: "completed".into(),
                quiet: None,
                figures,
                detail: json!({"differences":differences}),
            }
            .write(dir.path())
            .unwrap();
            results::read(&path).unwrap()
        };
        let (a, b) = (saved("a"), saved("b"));
        assert_eq!(a.outcome, "failed");
        assert_eq!(b.outcome, "failed");
        assert!(compare::compare(&[a], &[b]).is_err());
    }
}

#[test]
fn status_comparison_separates_transcripts_from_current_root_state() {
    let old = json!({"origins":[{"origin":"test","sessions":2}]});
    let mut later = json!({"origins":[
        {"origin":"empty","sessions":0,"state":"unavailable"},
        {"origin":"test","sessions":2,"state":"quiet","newest_active":null}
    ]});
    assert_eq!(status_content(&old), status_content(&later));
    later["origins"][1]["sessions"] = json!(1);
    assert_ne!(status_content(&old), status_content(&later));
}

#[test]
fn costs_follow_the_call_even_when_the_log_is_late() {
    // The safe log key for the caller ID "abc".
    let record = "<6>polylogue: slow read rows (6437b3ac38465133) failed in 28.5 ms, 1000 SQLite steps | waiting for a free reader 20.0 ms, query preparation 7.5 ms | statement: 1000 steps, 0 in full scans, 0 sorts, 1 runs, 7.5 ms: SELECT 1";
    let log = format!("read rows (another) answered in 1.0 ms, 9000 SQLite steps\n{record}\n");
    let cost = performance(&log, "abc").unwrap();
    assert_eq!(cost["outcome"], "failed");
    assert_eq!(cost["sqlite_steps"], 1000);
    assert_eq!(cost["reader_wait_ms"], 20.0);
    assert_eq!(cost["other_ms"], 8.5);
    assert_eq!(cost["stages_ms"]["query preparation"], 7.5);
    assert!(performance(&log, "missing").is_none());
    assert!(performance(&format!("{log}{record}"), "abc").is_none());
}

#[test]
fn an_unmeasured_request_and_a_failed_request_are_not_fast_requests() {
    let mut calls: Vec<_> = [200, 1, 4, 3, 5, 2]
        .into_iter()
        .map(|ms| {
            let mut call = search(json!(["A"]), "ok", None);
            call.seconds = f64::from(ms) / 1000.0;
            call.cost = Some(json!({"sqlite_steps": 1000, "reader_wait_ms": 1.0, "other_ms": 0.0}));
            call
        })
        .collect();
    calls[2].cost = None;
    let mut figures = Figures::default();
    record(&mut figures, "probe", &calls, true);
    assert_eq!(figures.get("probe.cold_ms"), Some(200.0));
    assert_eq!(figures.get("probe.warm_ms"), Some(3.0));
    assert_eq!(figures.get("probe.warm_p95_ms"), Some(5.0));
    assert_eq!(figures.get("probe.warm_sqlite_steps"), None);
    assert_eq!(figures.get("probe.warm_reader_wait_ms"), None);

    calls[3].failure = Some("deadline".into());
    let problems = check_answers(&mut None, "mcp", &calls);
    assert_eq!(problems, ["mcp request 4: deadline"]);
    record(&mut figures, "failed", &calls, problems.is_empty());
    assert_eq!(figures.get("failed.warm_p95_ms"), None);
    assert_eq!(figures.get("failed.warm_ms"), None);
}
