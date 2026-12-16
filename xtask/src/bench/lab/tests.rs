use super::*;

#[test]
fn slow_writer_names_the_index_scan_and_lock_wait() {
    let status = json!({"slow_statements":[{"connection":"writer","sql":"SELECT * FROM pragma_foreign_key_check","seconds":2.5}],
      "threads":[{"statements":[{"connection":"writer","sql":"UPDATE main.meta SET value = value","seconds":1.23}]}]});
    let reason = writer_cost(&status).unwrap();
    assert!(reason.contains("foreign_key_check") && reason.contains("1.23"));
    assert!(writer_cost(&json!({"slow_statements":[{"connection":"reader","sql":"SELECT * FROM pragma_foreign_key_check","seconds":2.5}]})).is_none());
}

#[test]
fn nested_foreign_key_check_counts_as_one_scan() {
    let mut status = json!({"slow_statements":[
        {"connection":"writer","sql":"PRAGMA foreign_key_check","seconds":0.7},
        {"connection":"writer","sql":"SELECT * FROM pragma_foreign_key_check","seconds":0.7}
    ]});
    assert!(writer_cost(&status).is_none());
    status["slow_statements"][0]["seconds"] = json!(1.4);
    assert!(writer_cost(&status).unwrap().contains("1.40s"));
}

#[test]
fn a_faster_candidate_can_still_scan_too_many_rows() {
    let tmp = tempfile::tempdir().unwrap();
    let run = |rate, messages, scans: u64| Run {
        rate,
        messages,
        seconds: 1.,
        peak: 1.,
        dir: tmp.path().into(),
        ledger: Some(
            json!({"vm_steps":messages,"full_scan_steps":scans,"busy_retries":0,"statements":[]}),
        ),
    };
    let base = run(100., 100, 10);
    assert!(compare(&base, &run(200., 200, 30)).is_ok());
    assert!(
        compare(&base, &run(200., 200, 31))
            .unwrap_err()
            .contains("full_scan_steps")
    );
    assert!(compare(&base, &run(49., 49, 0)).is_err());
}
