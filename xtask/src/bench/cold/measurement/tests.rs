use super::*;

#[test]
fn the_saved_outcome_requires_the_requested_population() {
    let status = json!({"store":{"messages":5, "search_pending":0, "summaries_pending":0}});
    let judge = |reason, expected, imports: &[Value], gaps, status: &Value| {
        Verdict::judge(reason, None, imports, gaps, status, expected)
    };
    let correct = judge("completed", Some(5), &[], vec![], &status);
    assert_eq!(correct.outcome, "completed");
    correct.check("cold", Path::new("run.json")).unwrap();
    let wrong = judge("completed", Some(6), &[], vec![], &status);
    assert_eq!(wrong.outcome, "failed");
    assert!(
        wrong
            .check("cold", Path::new("run.json"))
            .unwrap_err()
            .contains("expected 6 settled messages, observed 5")
    );
    for key in ["summaries_pending", "search_pending"] {
        let mut pending = status.clone();
        pending["store"][key] = json!(1);
        assert_eq!(
            judge("completed", Some(5), &[], vec![], &pending).outcome,
            "failed"
        );
    }
    let partial = [json!({"incomplete":true})];
    for reason in ["completed", "window"] {
        assert_eq!(
            judge(reason, None, &partial, vec![], &status).outcome,
            "imports_incomplete"
        );
        assert_eq!(
            judge(reason, None, &[], vec![json!("missing")], &status).outcome,
            "sources_incomplete"
        );
    }
    assert_eq!(
        judge("daemon_exited", Some(6), &partial, vec![], &status).outcome,
        "daemon_exited"
    );
}
