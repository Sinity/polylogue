use super::*;
use serde_json::json;

#[test]
fn codex_usage_and_rate_only_quota_reach_mcp() {
    let daemon = test_daemon::start("synthetic human prompt");
    let thread = "019a0000-0000-7000-8000-000000000001";
    let sessions = daemon.home.join(".codex/sessions/2026/10/23");
    std::fs::create_dir_all(&sessions).unwrap();
    let path = sessions.join(format!("rollout-synthetic-{thread}.jsonl"));
    let original = polylogue_testkit::codex::observations(thread);
    std::fs::write(&path, &original).unwrap();
    let id = polylogue_model::SessionId::parse(&format!("codex:{thread}")).unwrap();
    daemon.wait_for(|_| {
        let events = daemon
            .daemon
            .reads
            .reader()
            .unwrap()
            .events(&id)
            .unwrap_or_default();
        events.iter().filter(|e| e.kind == "usage_report").count() == 2
            && events.iter().any(|e| e.kind == "quota_report")
    });
    let embedded = crate::daemon::measure::embedded_quota_limits();
    assert!(embedded.iter().any(|(name, _)| *name == "claude-code"));
    assert!(!embedded.iter().any(|(name, _)| *name == "codex"));
    {
        use polylogue_store::measure::quota::{CurrentUse, current_cached};
        let reader = daemon.daemon.reads.reader().unwrap();
        // Just after the rate-only record in the fixture, inside its window.
        let windows = current_cached(
            &reader,
            1_792_749_610_000,
            &embedded,
            &mut Default::default(),
        )
        .unwrap();
        assert!(
            windows.iter().any(|w| w.tool == "codex"
                && w.window_minutes == 300
                && matches!(
                    w.state,
                    CurrentUse::Measured {
                        used_percent: 12.0,
                        ..
                    }
                )),
            "{windows:?}"
        );
    }
    let archive = polylogue_store::paths::HomePaths::of(&daemon.daemon.archive.root);
    let usage = crate::test_answers::ok(crate::mcp::tests::structured_call_as(
        &archive,
        "rows",
        json!({"selection":"sessions | measure usage"})
            .as_object()
            .unwrap()
            .clone(),
        "codex-usage",
    ));
    assert_eq!(usage["kind"], "listing");
    let usage = &usage["reply"];
    assert!(usage["data"]["messages"].is_null());
    assert_eq!(
        usage["data"]["recorded_usage"]["measured_completion_observations"],
        2
    );
    assert_eq!(usage["data"]["recorded_usage"]["known_usage"]["input"], 30);
    let quota = crate::test_answers::ok(crate::mcp::tests::structured_call_as(
        &archive,
        "rows",
        json!({"selection":"sessions | measure quota"})
            .as_object()
            .unwrap()
            .clone(),
        "codex-quota",
    ));
    assert_eq!(quota["kind"], "listing");
    let quota = &quota["reply"];
    let codex = quota["data"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["tool"] == "codex")
        .unwrap();
    assert_eq!(codex["unplaced"][0]["used_percent"], 12.0);
    assert!(codex["unplaced"][0]["measured_at"].is_null());
    assert_eq!(std::fs::read_to_string(path).unwrap(), original);
}
