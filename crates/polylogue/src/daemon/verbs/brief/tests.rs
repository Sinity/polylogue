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

#[test]
fn session_query_keeps_its_next_page_and_order() {
    let d = test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            for n in 2..=23 {
                let id = format!("s{n}");
                std::fs::write(
                    home.join(format!(".claude/projects/-p/{id}.jsonl")),
                    polylogue_testkit::claude_user(&format!("u{n}"), &id, "synthetic prompt"),
                )
                .unwrap();
            }
        },
        22,
        2,
    );
    let page = |cursor: Option<String>| {
        let mut step = json!({"verb":"brief","budget":10000});
        if let Some(cursor) = cursor {
            step["cursor"] = cursor.into();
        }
        let request = Call::new(
            "rows",
            json!({"selection":"sessions | sort by id","steps":[step]}),
        );
        let crate::protocol::line::StepAnswer::Brief(reply) =
            crate::test_answers::step(request.answer(&d.daemon))
        else {
            panic!("expected index")
        };
        assert!(reply.record.is_none());
        reply.prepared
    };
    let first = page(None);
    assert_eq!(first.refs.len(), 20);
    let next = first.next.expect("more session rows");
    assert!(first.text.contains(&next));
    let second = page(Some(next));
    assert!(second.next.is_none());
    let mut wanted: Vec<_> = (1..=23)
        .map(|n| format!("session:claude-code:s{n}"))
        .collect();
    wanted.sort();
    assert_eq!([first.refs, second.refs].concat(), wanted);
}

#[test]
fn a_brief_after_a_note_reads_its_own_line_write() {
    let d = test_daemon::start("synthetic task");
    let request = Call::new(
        "rows",
        json!({"selection":"session:claude-code:s1",
        "steps":[{"verb":"note","as":"lesson","text":"record the time zone"},{"verb":"brief"}]}),
    )
    .authorship(test_daemon::operator());
    let result = crate::test_answers::line(request.answer(&d.daemon));
    let reply = &result["reply"]["steps"][1]["outcome"]["reply"]["reply"];
    assert!(
        reply["prepared"]["text"]
            .as_str()
            .is_some_and(|text| text.contains("record the time zone")),
        "{result}"
    );
    assert!(reply["record"].is_null());
}

#[test]
fn selection_and_hook_record_keep_the_read_before_a_new_note() {
    use crate::daemon::service::handlers::selected_context;
    use polylogue_model::{
        Author,
        authorship::{Authorship, Channel},
    };
    let d = test_daemon::start("synthetic task");
    let parts = test_daemon::CallParts::new(
        &d.daemon,
        Authorship {
            author: Author::Agent(None),
            via: Channel::Hook,
        },
        "pinned-context",
    );
    let call = parts.call(&d.daemon);
    let mut selected = None;
    let answer = selected_context(&call, None, |reader, context| {
        let sessions = super::session_words(reader, "sessions", context)?;
        selected = Some(reader.read_position()?);
        let request = Call::new(
            "rows",
            json!({"selection":"session:claude-code:s1",
            "steps":[{"verb":"note","as":"lesson","text":"written after selection"}]}),
        )
        .authorship(test_daemon::operator());
        crate::test_answers::step(request.answer(&d.daemon));
        super::session_request(reader, context, sessions, None, Vec::new(), None)
    })
    .unwrap();
    let reply = crate::test_answers::ok(answer);
    assert!(!reply.prepared.text.contains("written after selection"));
    let position = reply.record.unwrap().read_position.unwrap();
    assert_eq!(Some(&position), selected.as_ref());
    let fresh = d.daemon.reads.reader().unwrap();
    assert!(fresh.read_position().unwrap().authored > position.authored);
}
