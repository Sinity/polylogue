use super::*;

#[test]
fn one_new_delivery_has_bounded_work_while_the_scan_grows() {
    let a = workloads(256).unwrap();
    let b = workloads(16384).unwrap();
    assert!(b[0].1 > 32 * a[0].1);
    assert!(b[1].1 <= 2 * a[1].1);
    assert!(b[2].1 <= 2 * a[2].1);
    assert!(b[3].1 <= 2 * a[3].1);
    assert!(b[4].1 <= 2 * a[4].1);
    assert_eq!(b.len(), 5);
}

#[test]
fn trace_omits_status_content_and_unknown_cpu_stays_unknown() {
    let t=trace(&json!({"samples":[{"id":7,"operation":"rows","wall_us":42,"start_us":12,"sql":"secret","request":"secret","stages_us":{"page":35},"intervals_us":[["page",2,37]]}]})).unwrap();
    assert!(!t.to_string().contains("secret"));
    let event = &t["traceEvents"][0];
    assert_eq!(event["args"]["stages_us"]["page"], 35);
    assert!(event["args"]["off_cpu_us"].is_null());
    assert_eq!(event["dur"], 42);
    let phase = &t["traceEvents"][1];
    assert_eq!(phase["ts"], 14);
    assert_eq!(phase["dur"], 35);
    assert_eq!(phase["tid"], event["tid"]);
}

#[test]
fn export_needs_a_paired_cost_increase_with_an_interval() {
    let mut report = json!({"paired":true,"figures":[{"figure":"read_bytes","verdict":"B higher","coverage":0.97}]});
    assert!(regression(&report));
    report["figures"][0]["coverage"] = json!(0.75);
    assert!(!regression(&report));
    report["figures"][0]["coverage"] = json!(0.97);
    report["figures"][0]["figure"] = json!("messages");
    assert!(!regression(&report));
}

#[test]
fn export_distinguishes_failed_status_older_daemons_and_empty_recorders() {
    let failed = recording(&json!({"outcome":"error","error":{"message":"secret"}})).unwrap_err();
    assert!(failed.contains("status --details"));
    assert!(!failed.contains("secret"));
    let old = recording(&json!({"value":{"pid":7}})).unwrap_err();
    assert!(old.contains("predate"));
    let empty = recording(&json!({"value":{"flight":{"samples":[]}}})).unwrap_err();
    assert!(empty.contains("no samples yet"));
}

#[test]
fn an_exported_capture_holds_known_fields_and_no_literal() {
    let captured = |sql: &str| {
        json!([{"trigger": 3, "statements_left_out": 0, "request": "secret",
                "sample": {"id": 4, "operation": "rows", "channel": "mcp", "arguments": "secret"},
                "statements": [{"sql": sql, "runs": 2, "steps": 90, "bound": "secret"}]}])
    };
    let kept = captures(&captured("SELECT a FROM t WHERE a=?")).unwrap();
    assert!(!kept.to_string().contains("secret"));
    assert_eq!(kept[0]["statements"][0]["steps"], 90);
    assert_eq!(
        (&kept[0]["id"], &kept[0]["trigger"]),
        (&json!(4), &json!(3))
    );
    let refused = captures(&captured("SELECT a FROM t WHERE a = 'secret'")).unwrap_err();
    assert!(refused.contains("literal") && !refused.contains("secret"));
}
