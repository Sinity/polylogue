//! Direct provider API calls through the real daemon: the client's capture
//! files at the origin's default directory are read into one session per
//! run, and a call appended while the daemon runs becomes readable.

use crate::cli::{caught_up_rows, start_daemon};
use std::io::Write;

const GOLDEN: &str =
    include_str!("../../../../examples/sources/direct-llm-api/judging-run/input.jsonl");

/// One more call of the golden run, answered.
fn appended_call() -> String {
    let request = serde_json::json!({
        "model": "claude-sonnet-5-5", "max_tokens": 256, "system": "Judge the claim.",
        "messages": [{"role": "user", "content": "Claim four."}]
    });
    let answer = serde_json::json!({
        "model": "claude-sonnet-5-5", "content": [{"type": "text", "text": "unclear"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1000, "output_tokens": 100, "service_tier": "standard"}
    });
    let record = |phase: &str, body: &serde_json::Value, ts: f64| {
        let mut payload = serde_json::json!({
            "attempt": 1, "call_id": "m4", "method": "POST", "phase": phase, "run": "judging",
            "url": "https://api.anthropic.com/v1/messages", "headers": {},
            "body": {"encoding": "utf-8", "data": body.to_string()},
        });
        if phase == "request" {
            payload["completeness"] = "response_pending".into();
        } else {
            payload["completeness"] = "complete".into();
            payload["http_status"] = 200.into();
        }
        serde_json::json!({
            "host": "workstation", "lane": "direct-llm-api", "payload": payload, "raw_ref": null,
            "schema": "sinnix-capture-v1", "schema_version": 1, "seq": 8, "ts": ts,
        })
        .to_string()
    };
    format!(
        "{}\n{}\n",
        record("request", &request, 1_796_650_010.0),
        record("result", &answer, 1_796_650_011.0)
    )
}

#[test]
fn captured_calls_are_one_session_per_run_and_new_calls_arrive() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let captures = home.join(".local/state/sinnix-llm");
    std::fs::create_dir_all(&captures).unwrap();
    let daily = captures.join("direct-llm-api-20261207.jsonl");
    std::fs::write(&daily, GOLDEN).unwrap();
    // The capture writer's own files are ignored, not read.
    std::fs::write(
        captures.join("direct-llm-api-index.jsonl"),
        "{\"file\":\"x\",\"seq\":1,\"ts\":1}\n",
    )
    .unwrap();
    std::fs::write(captures.join("direct-llm-api.seq"), "7\n").unwrap();
    let env = crate::Fixture::new(
        &dir.path().join("archive"),
        &home,
        &dir.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let sessions = caught_up_rows(
        &env,
        "sessions where origin:direct-llm-api physical:true",
        |rows| rows["count"] == 1,
    );
    assert_eq!(
        sessions["rows"][0]["id"], "direct-llm-api:judging",
        "{sessions}"
    );
    caught_up_rows(
        &env,
        "messages where origin:direct-llm-api | count",
        |rows| rows["rows"][0]["count"] == 8,
    );

    std::fs::OpenOptions::new()
        .append(true)
        .open(&daily)
        .unwrap()
        .write_all(appended_call().as_bytes())
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        let rows = caught_up_rows(&env, "messages where origin:direct-llm-api | count", |_| {
            true
        });
        if rows["rows"][0]["count"] == 11 {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the new call never arrived: {rows}"
        );
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    // The appended answer is priced: 1000 input and 100 output tokens of
    // claude-sonnet-5-5 at $2 and $10 per million, $0.003; the golden
    // run's answers add 2 × (12 × $2 + 3 × $10) per million, $0.000108.
    let cost = caught_up_rows(
        &env,
        "messages where origin:direct-llm-api role:assistant | agg sum(cost)",
        |_| true,
    );
    assert_eq!(
        cost["rows"][0]["sum_cost"],
        serde_json::json!(0.003108),
        "{cost}"
    );
    assert_eq!(cost["rows"][0]["unknown_cost"], 0, "{cost}");
}
