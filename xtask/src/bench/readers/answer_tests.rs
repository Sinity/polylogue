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
        1,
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
        1,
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
