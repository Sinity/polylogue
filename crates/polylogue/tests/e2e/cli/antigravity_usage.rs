//! What Antigravity conversations used, through the real CLI: the tool
//! writes token counts and a model name with an effort, and no dollars.
use super::*;
use serde_json::{Value, json};

struct Steps(String);

impl Steps {
    fn new() -> Self {
        Self(String::new())
    }

    fn step(mut self, source: &str, kind: &str, at: &str, fields: &Value) -> Self {
        let mut row = json!({"step_index": self.0.lines().count(), "source": source,
            "type": kind, "status": "DONE", "created_at": at});
        let row = row.as_object_mut().unwrap();
        row.extend(fields.as_object().unwrap().clone());
        self.0 += &format!("{}\n", json!(row));
        self
    }

    fn asks(self, at: &str, text: &str) -> Self {
        let content = format!("<USER_REQUEST>\n{text}\n</USER_REQUEST>");
        self.step(
            "USER_EXPLICIT",
            "USER_INPUT",
            at,
            &json!({"content": content}),
        )
    }

    /// `counts` are the uncached input, the cache reads and the output.
    fn answers(self, at: &str, model: &str, counts: [u64; 3]) -> Self {
        let [input, cached, output] = counts;
        let fields = json!({"content": "Done.", "thinking": "The output counts this too.",
            "model": model, "input_tokens": input, "cache_read_tokens": cached,
            "output_tokens": output});
        self.step("MODEL", "PLANNER_RESPONSE", at, &fields)
    }

    fn write(&self, home: &Path, tool: &str, conversation: &str) {
        let logs = home.join(format!(
            ".gemini/{tool}/brain/{conversation}/.system_generated/logs"
        ));
        std::fs::create_dir_all(&logs).unwrap();
        std::fs::write(logs.join("transcript_full.jsonl"), &self.0).unwrap();
    }
}

fn usage(env: &crate::Fixture, query: &str) -> Value {
    let out = cli(env, &["--json", &format!("{query} | measure usage")]);
    assert!(out.status.success(), "{out:?}");
    listing(json(&out))["data"].clone()
}

/// Google's list prices per million tokens at the times of the responses:
/// Helium $1.50, $0.075 cached and $7.50 out since 2026-12-18, Neon $3.00,
/// $0.15 and $15.00, Carbon $4.00, $0.20 and $20.00.
#[test]
fn each_response_is_priced_once_by_its_model_and_day_and_dollars_nobody_reported_stay_missing() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let env = crate::Fixture::under(dir.path());
    // A conversation begun before the model had a price goes on after.
    Steps::new()
        .asks("2026-12-14T10:00:00Z", "Read the parser")
        .answers("2026-12-14T10:00:05Z", "gemini-helium", [1000, 0, 100])
        .asks("2026-12-22T09:00:00Z", "Now fix it")
        // 2000·1.5 + 40000·0.075 + 600·7.5 = 10 500 micro-USD.
        .answers(
            "2026-12-22T09:00:10Z",
            "gemini-helium-high",
            [2000, 40_000, 600],
        )
        .write(&home, "antigravity-cli", "older");
    Steps::new()
        .asks("2026-12-23T10:00:00Z", "Compare the efforts")
        // 3000 + 1500 + 3000, 3000 + 1500 + 6000 and twice 4000 + 2000 + 2000.
        .answers(
            "2026-12-23T10:00:10Z",
            "gemini-4-neon-high",
            [1000, 10_000, 200],
        )
        .answers(
            "2026-12-23T10:00:20Z",
            "gemini-4-neon-xhigh",
            [1000, 10_000, 400],
        )
        .answers(
            "2026-12-23T10:00:30Z",
            "gemini-4-carbon-high",
            [1000, 10_000, 100],
        )
        .answers(
            "2026-12-23T10:00:40Z",
            "gemini-4-carbon",
            [1000, 10_000, 100],
        )
        .answers(
            "2026-12-23T10:00:50Z",
            "gemini-example-high",
            [1000, 10_000, 100],
        )
        .step(
            "MODEL",
            "PLANNER_RESPONSE",
            "2026-12-23T10:01:00Z",
            &json!({"content": "No counts.", "model": "gemini-helium"}),
        )
        .write(&home, "antigravity-ide", "efforts");
    let _daemon: crate::cli::Daemon = start_daemon(&env);

    let window = "sessions where since:2026-12-20 until:2026-12-26";
    let in_window = usage(&env, window);
    assert_eq!(in_window["sessions"], 2, "{in_window}");
    assert_eq!(in_window["messages"], 7);
    let tokens = &in_window["tokens"];
    assert_eq!(tokens["input"]["tokens"], 7000);
    assert_eq!(tokens["cached_input"]["tokens"], 90_000);
    assert_eq!(tokens["output"]["tokens"], 1500);
    assert_eq!(tokens["output"]["unknown_messages"], 1);
    // The tool counts neither thinking nor cache writes apart.
    for kind in ["reasoning", "cache_write"] {
        assert_eq!(tokens[kind]["tokens"], 0, "{kind}");
        assert_eq!(tokens[kind]["unknown_messages"], 7, "{kind}");
    }
    let cost = &in_window["api_cost"];
    assert_eq!(cost["known"]["nusd"], 44_500_000);
    assert_eq!(cost["priced_messages"], 5);
    assert_eq!(cost["unpriced_messages"], 2);
    let reported = &in_window["reported_cost"];
    assert_eq!(reported["known"], Value::Null);
    assert_eq!(reported["priced_messages"], 0);
    assert_eq!(reported["unpriced_messages"], 7);
    let by_model = in_window["by_model"].as_array().unwrap();
    let model_cost = |name: &str| {
        let row = by_model.iter().find(|row| row["model"] == name).unwrap();
        row["api_cost"]["known"]["nusd"].clone()
    };
    assert_eq!(model_cost("gemini-helium-high"), 10_500_000);
    assert_eq!(model_cost("gemini-4-neon-high"), 7_500_000);
    assert_eq!(model_cost("gemini-4-neon-xhigh"), 10_500_000);
    assert_eq!(model_cost("gemini-4-carbon-high"), 8_000_000);
    assert_eq!(model_cost("gemini-4-carbon"), 8_000_000);
    assert_eq!(model_cost("gemini-example-high"), Value::Null);
    assert_eq!(model_cost("gemini-helium"), Value::Null);
    let unpriced = in_window["unpriced_models"].as_array().unwrap();
    assert_eq!(unpriced.len(), 1, "{unpriced:?}");
    assert_eq!(unpriced[0]["model"], "gemini-example-high");

    // Without bounds the response before the model's first price is counted
    // too, as one whose cost is unknown.
    let whole = usage(&env, "sessions");
    assert_eq!(whole["messages"], 8);
    assert_eq!(whole["api_cost"]["known"]["nusd"], 44_500_000);
    assert_eq!(whole["api_cost"]["unpriced_messages"], 3);
    let unpriced = whole["unpriced_models"].as_array().unwrap();
    let models: Vec<&Value> = unpriced.iter().map(|row| &row["model"]).collect();
    assert_eq!(models.len(), 2, "{unpriced:?}");
    assert!(models.contains(&&json!("gemini-helium")), "{unpriced:?}");

    let text = cli(&env, &[&format!("{window} | measure usage")]);
    let text = String::from_utf8(text.stdout).unwrap();
    let line = "API-equivalent $0.04 + 2 unpriced · tool-reported unknown (7 unpriced)";
    assert!(text.contains(line), "{text}");
}
