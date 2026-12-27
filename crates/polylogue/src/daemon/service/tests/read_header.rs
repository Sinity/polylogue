//! A session reading's header states the session's figures as the sessions
//! unit computes them. Expected values are the Morrow facts
//! (`examples/morrow/FACTS.md`): session #2, its subagent #3 and web chat #7.
use crate::test_daemon::{self, Call, TestDaemon};
use polylogue_model::read::{Figure, ReadPage, ValueState};
use serde_json::json;

const DATE_PARSING: &str = "claude-code:7f3a2c10-0002-4000-8000-000000000002";
const ITS_SUBAGENT: &str = "claude-code:agent-a7f3a2c1000000003";
const WEB_CHAT: &str = "chatgpt:68f0a1b2-0007-8000-8000-000000000007";

fn read(d: &TestDaemon, session: &str) -> ReadPage {
    crate::test_answers::read(
        Call::new(
            "rows",
            json!({"selection":format!("session:{session}"),"steps":[{"verb":"read","budget":2000}]}),
        )
        .answer(&d.daemon),
    )
}

#[track_caller]
fn figure<'a>(page: &'a ReadPage, name: &str) -> &'a Figure {
    page.document
        .header
        .figures
        .iter()
        .find(|figure| figure.name == name)
        .unwrap_or_else(|| panic!("no figure {name}: {:?}", page.document.header.figures))
}

#[track_caller]
fn known(page: &ReadPage, name: &str) -> serde_json::Value {
    match &figure(page, name).value {
        ValueState::Value { value } => value.clone(),
        other => panic!("{name} is {other:?}"),
    }
}

fn terminal(page: &ReadPage) -> String {
    let mut bytes = Vec::new();
    polylogue_render::encode_document(
        &page.document,
        polylogue_render::Format::Terminal,
        polylogue_render::EncodeOptions {
            commands: Some(crate::commands::declarations().as_ref()),
            ..Default::default()
        },
        &mut bytes,
    )
    .unwrap();
    String::from_utf8(bytes).unwrap()
}

/// The session's row in a listing of these fields.
fn listed(d: &TestDaemon, session: &str, fields: &[&str]) -> serde_json::Value {
    crate::test_answers::ok(
        Call::new(
            "rows",
            json!({"selection":format!("sessions where id:{session} kind:*"),"fields":fields}),
        )
        .answer(&d.daemon),
    )["reply"]["rows"][0]
        .clone()
}

#[test]
fn a_session_header_states_the_summary_figures_and_the_terminal_shows_them() {
    let d = test_daemon::start_over_morrow(&|_| {});
    crate::test_answers::line(
        Call::new(
            "rows",
            json!({"selection":format!("session:{DATE_PARSING}"),"steps":[{"verb":"tag","name":"project:morrow"}]}),
        )
        .by_operator()
        .answer(&d.daemon),
    );
    let page = read(&d, DATE_PARSING);
    let names: Vec<&str> = page
        .document
        .header
        .figures
        .iter()
        .map(|figure| figure.name.as_str())
        .collect();
    assert_eq!(
        names,
        [
            "started",
            "last_active",
            "wall_span",
            "clustered_time",
            "model",
            "messages",
            "human_prompts",
            "tool_calls",
            "errors",
            "cost",
            "cost_complete",
            "subagent_cost",
            "live",
            "time_parties",
            "tags",
            "short_reference",
            "url"
        ]
    );
    // Morrow session #2: 10:00 to 11:15 in Warsaw, 18 own messages, three
    // human prompts, thirteen tool calls of which one failed.
    assert_eq!(known(&page, "started"), "2026-10-02T08:00:00Z");
    assert_eq!(known(&page, "last_active"), "2026-10-02T09:15:00Z");
    assert_eq!(known(&page, "wall_span"), 75 * 60_000);
    assert_eq!(figure(&page, "wall_span").unit.as_deref(), Some("ms"));
    assert_eq!(known(&page, "model"), "claude-fable-5-1");
    assert_eq!(known(&page, "messages"), 18);
    assert_eq!(known(&page, "human_prompts"), 3);
    assert_eq!(known(&page, "tool_calls"), 13);
    assert_eq!(known(&page, "errors"), 1);
    assert_eq!(known(&page, "live"), "ended");
    assert_eq!(known(&page, "tags"), json!(["project:morrow"]));
    assert_eq!(figure(&page, "url").value, ValueState::NotApplicable);
    // Morrow's Claude Code sessions share their first eight characters, so
    // the short reference goes one character past where #1's ID differs.
    assert_eq!(known(&page, "short_reference"), "claude-code:7f3a2c10-0002");
    assert_eq!(
        read(&d, "claude-code:7f3a2c10-0002").document.header.target,
        format!("session:{DATE_PARSING}")
    );
    // Money is the listing's: the same fields of the same session.
    let row = listed(
        &d,
        DATE_PARSING,
        &["cost", "cost_complete", "subagent_cost"],
    );
    assert!(row["cost"].as_f64().unwrap() > 0.0, "{row}");
    for name in ["cost", "cost_complete", "subagent_cost"] {
        assert_eq!(known(&page, name), row[name], "{name}");
    }
    assert_eq!(figure(&page, "cost").unit.as_deref(), Some("USD"));
    // #3 is its one subagent, so the subagent cost is that session's own.
    let subagent = read(&d, ITS_SUBAGENT);
    assert_eq!(known(&page, "subagent_cost"), known(&subagent, "cost"));
    assert_eq!(known(&subagent, "subagent_cost"), 0.0);
    assert_eq!(known(&subagent, "messages"), 6);

    let dollars = |value: serde_json::Value| {
        polylogue_model::money::usd_display(
            polylogue_model::money::nusd_from_usd(&value.to_string()).unwrap(),
        )
    };
    let text = terminal(&page);
    let lines: Vec<&str> = text.lines().skip(2).take(3).collect();
    assert_eq!(
        lines,
        [
            "claude-code · 2026-10-02 08:00–09:15 (1h 15m wall, 1h 2m clustered: model 39m, awaiting input 7m, file_read 7m, subagent 7m) · /home/op/morrow · branch main",
            &format!(
                "claude-fable-5-1 · 18 messages · 3 prompts · 13 tool calls (1 error) · {} (+ {} in subagents)",
                dollars(known(&page, "cost")),
                dollars(known(&page, "subagent_cost"))
            ),
            "tags project:morrow",
        ],
        "{text}"
    );
    // A session with no subagents says nothing about them.
    let text = terminal(&subagent);
    assert!(
        text.lines()
            .nth(3)
            .is_some_and(|line| line.ends_with(&dollars(known(&subagent, "cost")))),
        "{text}"
    );
}

#[test]
fn a_web_chat_header_carries_its_provider_page_and_unknown_cost_stays_unknown() {
    let d = test_daemon::start_over_morrow(&|_| {});
    // The web chats of Morrow are exports, which enter by import.
    let export = polylogue_testkit::morrow_dir().join("chatgpt/export/conversations.json");
    let before = crate::test_answers::ok(Call::new("status", json!({})).answer(&d.daemon))["store"]
        ["sessions_physical"]
        .as_u64()
        .unwrap();
    crate::test_answers::ok(
        Call::new("import", json!({"paths":[export]}))
            .by_operator()
            .answer(&d.daemon),
    );
    d.wait_for(|status| status["store"]["sessions_physical"] == before + 1);
    let page = read(&d, WEB_CHAT);
    assert_eq!(
        known(&page, "url"),
        "https://chatgpt.com/c/68f0a1b2-0007-8000-8000-000000000007"
    );
    // A subscription chat records no usage: its cost is unknown, not zero.
    assert_eq!(
        figure(&page, "cost").value,
        ValueState::Unknown { reason: None }
    );
    let text = terminal(&page);
    assert!(text.contains(" · cost unknown\n"), "{text}");
    assert!(
        text.contains("\nhttps://chatgpt.com/c/68f0a1b2-0007-8000-8000-000000000007\n"),
        "{text}"
    );
}
