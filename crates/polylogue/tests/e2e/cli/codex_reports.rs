use super::claude_account_text::{messages, reading};
use super::*;

const THREAD: &str = "019a0000-0000-7000-8000-000000000001";

#[test]
fn codex_counts_usage_and_keeps_recorded_text() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let archive = dir.path().join("archive");
    let sessions = home.join(".codex/sessions/2026/10/23");
    std::fs::create_dir_all(&sessions).unwrap();
    let source = sessions.join(format!("rollout-synthetic-{THREAD}.jsonl"));
    let original = polylogue_testkit::codex::observations(THREAD);
    std::fs::write(&source, &original).unwrap();
    let env = crate::Fixture::under(dir.path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let status = wait_caught_up(&env);
    assert_eq!(status["store"]["sessions"], 1);
    let out = cli(&env, &["--json", "sessions | measure usage"]);
    assert!(out.status.success(), "{out:?}");
    let answer = listing(json(&out));
    let data = &answer["data"];
    assert_eq!(
        data["recorded_usage"]["measured_completion_observations"],
        2
    );
    assert!(data["messages"].is_null());
    assert_eq!(data["unknown_boundary_items"], 3);
    assert_eq!(data["recorded_usage"]["known_usage"]["input"], 30);
    assert_eq!(data["recorded_usage"]["known_usage"]["output"], 5);
    assert_eq!(data["api_cost"]["unpriced_messages"], 0);
    let text = cli(&env, &["sessions | measure usage"]);
    assert!(text.status.success(), "{text:?}");
    let text = String::from_utf8(text.stdout).unwrap();
    assert!(text.contains("unknown responses"), "{text}");
    assert!(text.contains("2 recorded usage observations"), "{text}");
    let daily = cli(&env, &["--json", "sessions | measure daily:tokens"]);
    assert!(daily.status.success(), "{daily:?}");
    let daily = listing(json(&daily));
    let daily = &daily["data"];
    assert_eq!(daily["covers"], "recorded_known_values");
    assert_eq!(daily["timed_by"], "source_record_time");
    assert_eq!(daily["incomplete"], true);
    assert_eq!(daily["unknown_spend_time"], true);
    assert_eq!(
        daily["days"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d[1].as_f64().unwrap())
            .sum::<f64>(),
        35.0
    );
    assert_eq!(
        daily["baseline_7d"].as_array().unwrap().len(),
        daily["days"].as_array().unwrap().len()
    );
    assert!(
        daily["baseline_7d"]
            .as_array()
            .unwrap()
            .iter()
            .all(serde_json::Value::is_null)
    );
    assert!(daily["changes"].as_array().unwrap().is_empty());
    let quota = cli(&env, &["--json", "sessions | measure quota"]);
    assert!(quota.status.success(), "{quota:?}");
    let quota = listing(json(&quota));
    let codex = quota["data"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["tool"] == "codex")
        .unwrap();
    assert_eq!(codex["unplaced"][0]["used_percent"], 12.0);
    assert!(codex["unplaced"][0]["measured_at"].is_null());
    wait_status(&env, |s| s["store"]["search_pending"] == 0);
    let query = cli(&env, &["--json", "messages where publicneedle"]);
    assert!(query.status.success(), "{query:?}");
    let query = listing(json(&query));
    assert_eq!(query["count"], 1);
    assert_eq!(query["rows"][0]["id"], "codex:c1");
    let id = format!("codex:{THREAD}");
    let read = reading(&env, &id, &["--view", "dialogue"]);
    assert!(!read.document.items.is_empty());
    let shown = messages(&env, &id);
    assert_eq!(shown.len(), 5);
    let selected = shown
        .iter()
        .find(|message| message["id"] == "codex:c1")
        .unwrap();
    assert_eq!(
        selected["blocks"][0]["text"],
        "synthetic-private-tail -----END PRIVATE KEY----- publicneedle"
    );
    let pool = polylogue_store::ReadPool::observe(&polylogue_store::paths::HomePaths::of(&archive))
        .unwrap();
    let reader = pool.reader().unwrap();
    let raw = reader
        .messages(&polylogue_model::SessionId::parse(&id).unwrap(), false)
        .unwrap();
    assert_eq!(raw.len(), 5);
    for (stored, shown) in raw.iter().zip(&shown) {
        assert_eq!(serde_json::to_value(stored).unwrap(), *shown);
    }
    assert!(raw.iter().any(|m| {
        m.id.to_string() == "codex:c1"
            && serde_json::to_string(m)
                .unwrap()
                .contains("synthetic-private-tail")
    }));
    let child = raw
        .iter()
        .find(|m| m.id.to_string() == "codex:native-child")
        .unwrap();
    let calls = cli(
        &env,
        &["--json", "tool_calls", "--fields", "tool,outcome,exit_code"],
    );
    assert!(calls.status.success(), "{calls:?}");
    let result = listing(json(&calls));
    let rows = result["rows"].as_array().unwrap();
    let command = rows.iter().find(|r| r["tool"] == "exec_command").unwrap();
    assert_eq!(command["outcome"], "ok");
    assert_eq!(command["exit_code"], 0);
    let other = rows.iter().find(|r| r["tool"] == "synthetic_tool").unwrap();
    assert_eq!(other.get("exit_code"), Some(&serde_json::Value::Null));
    let full = reading(&env, &id, &["--show", "tools:full,harness:full"]);
    let exits = full
        .document
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            polylogue_model::read::ItemKind::Call { call } => call.exit,
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(exits, [0]);
    assert_eq!(child.model, None);
    assert_eq!(
        child.prompt_kind,
        Some(polylogue_model::PromptKind::Harness)
    );
    assert_eq!(std::fs::read_to_string(source).unwrap(), original);
}

/// `prices.toml` beside the configuration replaces the built-in row of its
/// model (`docs/measures.md`, The price catalog): the recorded reports of
/// 10 + 2 and 20 + 3 tokens cost 1 USD per million input and 2 USD per
/// million output tokens, 14 000 + 26 000 nano-USD.
#[test]
fn a_price_override_file_prices_the_daemons_costs() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let config = dir.path().join("config");
    let sessions = home.join(".codex/sessions/2026/10/23");
    std::fs::create_dir_all(&sessions).unwrap();
    std::fs::write(
        sessions.join(format!("rollout-synthetic-{THREAD}.jsonl")),
        polylogue_testkit::codex::observations(THREAD),
    )
    .unwrap();
    std::fs::create_dir_all(config.join("polylogue")).unwrap();
    std::fs::write(
        config.join("polylogue/prices.toml"),
        "[models.\"gpt-6.1-sol\"]\neffective = \"2026-10-01\"\ninput = 1\noutput = 2\n",
    )
    .unwrap();
    let env = crate::Fixture::under(dir.path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let status = wait_caught_up(&env);
    assert_eq!(status["store"]["sessions"], 1);
    let prices = cli(&env, &["--json", "prices where name:gpt-6.1-sol"]);
    assert!(prices.status.success(), "{prices:?}");
    let prices = listing(json(&prices));
    let rows = prices["rows"].as_array().unwrap();
    assert!(
        rows.iter()
            .any(|r| r["source"] == "builtin" && r["effective"].is_null()),
        "{rows:?}"
    );
    let base = rows.iter().find(|r| r["source"] == "builtin").unwrap();
    assert_eq!(base["long"]["above"], 272000);
    let changed = rows.iter().find(|r| r["source"] == "prices.toml").unwrap();
    assert_eq!(changed["effective"], "2026-10-01");
    assert_eq!(changed["input"].as_f64(), Some(1.));
    assert_eq!(changed["output"].as_f64(), Some(2.));
    let out = cli(&env, &["--json", "sessions | measure usage"]);
    assert!(out.status.success(), "{out:?}");
    let answer = listing(json(&out));
    let data = &answer["data"];
    assert_eq!(data["recorded_usage"]["known_api_cost"]["nusd"], 40_000);
    assert!(
        data["price_catalog"]
            .as_str()
            .unwrap()
            .ends_with("with overrides"),
        "{data}"
    );
}

/// A malformed `prices.toml` is refused with its line and field: status
/// shows the refusal as a problem and the built-in catalog's hash stays in
/// force.
#[test]
fn status_shows_the_price_catalog_and_a_refused_override_file() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config");
    std::fs::create_dir_all(config.join("polylogue")).unwrap();
    std::fs::write(
        config.join("polylogue/prices.toml"),
        "[models.\"gpt-6.1-sol\"]\ninput = 1\noutput = 2\nsurcharge = 3\n",
    )
    .unwrap();
    let env = crate::Fixture::under(dir.path());
    let _daemon: crate::cli::Daemon = start_daemon(&env);
    let status = wait_caught_up(&env);
    let prices = &status["prices"];
    assert_eq!(prices["hash"].as_str().unwrap().len(), 64, "{prices}");
    assert!(
        !prices["label"]
            .as_str()
            .unwrap()
            .ends_with("with overrides"),
        "{prices}"
    );
    let error = prices["error"].as_str().unwrap();
    assert!(
        error.contains("line 4") && error.contains("surcharge"),
        "{error}"
    );
    let out = cli(&env, &["status"]);
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("price overrides refused"), "{text}");
    assert!(
        text.contains(&format!("prices {}", prices["label"].as_str().unwrap())),
        "{text}"
    );
}
