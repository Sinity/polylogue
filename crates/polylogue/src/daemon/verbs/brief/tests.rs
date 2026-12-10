use crate::test_daemon::{self, Call};
use serde_json::{Value, json};

#[test]
fn brief_routes_by_selection_form() {
    let d = test_daemon::start("a clock discussion");
    let brief = |selection: Option<&str>| {
        let mut rows = json!({"steps": [{"verb": "brief", "cwd": d.home}]});
        if let Some(selection) = selection {
            rows["selection"] = Value::from(selection);
        }
        crate::test_answers::line(Call::new("rows", rows).answer(&d.daemon))
    };
    let directory = brief(None);
    assert_eq!(
        directory["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"]["event"],
        "session_start",
        "{directory}"
    );
    let session = brief(Some("session:claude-code:s1"));
    assert_eq!(
        session["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"]["event"],
        "session_brief",
        "{session}"
    );
    let words = brief(Some("clock"));
    assert_eq!(
        words["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"]["event"],
        "search_brief",
        "{words}"
    );
    let selected = brief(Some("messages where clock"));
    let reply = &selected["reply"]["steps"][0]["outcome"]["reply"]["reply"];
    assert!(
        reply["prepared"]["text"]
            .as_str()
            .unwrap()
            .contains("rows brief")
    );
    assert!(
        reply["prepared"]["text"]
            .as_str()
            .unwrap()
            .contains("a clock discussion")
    );
    assert!(reply["record"].is_null());
    let rows = brief(Some("sessions"));
    assert_eq!(
        rows["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"]["event"],
        "session_brief",
        "{rows}"
    );
}

#[test]
fn pasted_mentions_share_one_brief_and_report_unresolved_prefixes() {
    let daemon = test_daemon::start("a clock discussion");
    let rows = json!({"steps": [{"verb": "brief", "mentions": [
        "session:claude-code:s1", "session:claude-code:s1", "badc0dea"
    ]}]});
    let answer = crate::test_answers::line(Call::new("rows", rows).answer(&daemon.daemon));
    let prepared = &answer["reply"]["steps"][0]["outcome"]["reply"]["reply"]["prepared"];
    assert_eq!(prepared["event"], "session_brief", "{answer}");
    let text = prepared["text"].as_str().unwrap();
    assert_eq!(
        text.matches("Polylogue takeover of session claude-code:s1")
            .count(),
        1
    );
    assert!(
        prepared["left_out"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item["item"] == "badc0dea"),
        "{answer}"
    );
}

#[test]
fn brief_keeps_envelope_budget_until_step_overrides_it() {
    use crate::daemon::handler::Operation;
    use command_surface::TokenBudget;
    let d = test_daemon::start("a clock discussion");
    let authorship = polylogue_reading::operation::Context::worker_authorship("brief-test");
    let parts = test_daemon::CallParts::new(&d.daemon, authorship, "budget-brief")
        .cwd(d.home.clone())
        .budget(TokenBudget::Tokens(0));
    let call = parts.call(&d.daemon);
    let brief = |step: Value| {
        let rows = serde_json::from_value(json!({"steps": [step]})).unwrap();
        let answer = crate::daemon::service::line::Line::run(rows, &call).unwrap();
        serde_json::to_value(answer.value().unwrap()).unwrap()
    };
    let too_small = brief(json!({"verb": "brief"}));
    assert_eq!(
        too_small["reply"]["steps"][0]["outcome"]["status"], "failed",
        "{too_small}"
    );
    let overridden = brief(json!({"verb": "brief", "budget": 10000}));
    assert_eq!(
        overridden["reply"]["steps"][0]["outcome"]["status"], "done",
        "{overridden}"
    );
}
