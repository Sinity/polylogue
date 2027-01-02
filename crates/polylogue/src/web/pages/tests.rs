use super::*;
use serde_json::json;

/// A listing's answer with `reply` as its reply, for a section of a view.
fn listed(reply: Value) -> command_surface::Answer<Value> {
    command_surface::Answer::ok(json!({"kind": "listing", "reply": reply}))
}

/// Home over `status`, with no session waiting, running or recent.
fn home_over(status: &Value) -> String {
    let none = listed(json!({"columns": [], "rows": [], "count": 0}));
    let section = Listed {
        answer: &none,
        command: "polylogue -- query:recent",
    };
    let answer = command_surface::Answer::ok(status.clone());
    let mut body = overview(
        &Listed {
            answer: &answer,
            command: "polylogue status",
        },
        &jiff::tz::TimeZone::UTC,
    );
    for (title, always) in [
        ("Waiting on you", false),
        ("Running", false),
        ("Recent sessions", true),
    ] {
        body.push_str(&super::section(title, &section, always));
    }
    body
}

#[test]
fn partial_cost_and_unknown_denominators_match_cli_accounting() {
    let usage = listed(json!({"data": {
        "messages": null, "sessions": 2,
        "tokens": {"input": {"tokens": 40, "unknown_messages": 1, "response_total_unknown": true}},
        "api_cost": {"known": {"nusd": 1_250_000_000_i64, "usd": 1.25}, "priced_messages": 1, "unpriced_messages": 1, "response_total_unknown": true},
        "reported_cost": {"known": null, "unpriced_messages": 2},
        "by_model": [], "price_catalog": "synthetic"
    }}));
    let failed = command_surface::Answer::<Value>::error(command_surface::Failure::new(
        command_surface::FailureKind::Internal,
        "the read deadline was exceeded",
    ));
    let scope = "repo:<script>";
    let mut page = cost_form(scope);
    for (index, (answer, command)) in [
        (&usage, "polylogue -- usage"),
        (&failed, "polylogue -- daily"),
        (&failed, "polylogue -- by-cost"),
    ]
    .into_iter()
    .enumerate()
    {
        page.push_str(&cost_part(index, scope, &Listed { answer, command }));
    }
    // The text view, as the command line prints it.
    assert!(page.contains(
        "unknown responses in 2 sessions · input 40 known + unknown response usage · cached 0"
    ));
    assert!(page.contains(
        "API-equivalent $1.25 known + unknown response usage · tool-reported unknown (2 unpriced)"
    ));
    // The cards give the same figures in the same words: a known part is
    // the figure, what is unknown beside it stays said, and unknown is
    // never zero.
    assert!(page.contains(concat!(
        "<div class=\"card\"><div class=\"label\">API-equivalent cost</div>",
        "<div class=\"figure\">$1.25</div><div class=\"detail\">known + unknown response usage</div></div>"
    )), "{page}");
    assert!(
        page.contains(concat!(
            "<div class=\"card\"><div class=\"label\">Tool-reported cost</div>",
            "<div class=\"figure\">unknown</div><div class=\"detail\">(2 unpriced)</div></div>"
        )),
        "{page}"
    );
    assert!(
        page.contains(concat!(
            "<div class=\"card\"><div class=\"label\">Responses</div>",
            "<div class=\"figure\">unknown</div><div class=\"detail\">in 2 sessions</div></div>"
        )),
        "{page}"
    );
    // A part whose query failed says so in place, beside the parts that answered.
    assert_eq!(
        page.matches("the read deadline was exceeded").count(),
        2,
        "{page}"
    );
    assert!(!page.contains("repo:<script>"));
    assert!(page.contains("repo:&lt;script&gt;"));
}

/// Home's status line is the status reply's headline, with when the
/// sources were last checked.
#[test]
fn the_overview_leads_with_the_status_replys_headline() {
    let status = json!({
        "store": null,
        "headline": {
            "state": "problem",
            "words": "a <source> is not authorized",
            "problems": ["a <source> is not authorized", "prices.toml was refused"],
            "line": "a <source> is not authorized (+1 more)",
        },
        "last_report_at": "2026-10-08T10:00:00Z",
    });
    let page = home_over(&status);
    assert!(
        page.contains(concat!(
            "<p class=\"status-line\" data-headline=\"problem\">",
            "a &lt;source&gt; is not authorized · checked 10:00</p>"
        )),
        "{page}"
    );
    // Up to date, with nothing else to say and no check yet.
    let status = json!({"store": null, "headline": {"state": "up_to_date", "words": "up to date", "line": "up to date"}});
    let page = home_over(&status);
    assert!(
        page.contains(
            "<p class=\"status-line\" data-headline=\"up_to_date\">up to date</p><section"
        ),
        "{page}"
    );
}

#[test]
fn the_overview_shows_zero_as_zero_and_what_was_not_read_as_unknown() {
    let status = json!({"store": crate::protocol::status::Store {
        figures: polylogue_store::Status {
            sessions: 2,
            sessions_physical: 3,
            totals: Some(polylogue_store::read::SummaryTotals { messages: 0, tool_calls: 0 }),
            ..Default::default()
        },
        ..Default::default()
    }});
    let page = home_over(&status);
    assert!(
        page.contains(concat!(
            "<div class=\"card\"><div class=\"label\">Sessions</div><div class=\"figure\">2</div>",
            "<div class=\"detail\">3 counting subagents and resumes on their own</div></div>"
        )),
        "{page}"
    );
    assert!(
        page.contains(concat!(
            "<div class=\"card\"><div class=\"label\">Messages</div><div class=\"figure\">0</div>",
            "<div class=\"detail\">0 tool calls</div></div>"
        )),
        "{page}"
    );
    // Live sessions the status did not read are unknown, not none.
    assert!(
        page.contains(
            "<div class=\"label\">Waiting on you · running</div><div class=\"figure\">unknown</div>"
        ),
        "{page}"
    );
    // With nothing waiting or running those sections are left out; the
    // recent sessions always show, here as having none.
    assert!(!page.contains("<h2>Waiting on you</h2>"));
    assert!(!page.contains("<h2>Running</h2>"));
    assert!(page.contains("<h2>Recent sessions</h2>"), "{page}");
}

#[test]
fn the_overview_names_a_total_that_could_not_be_read() {
    let page = home_over(&json!({"store":null,"totals_error":"index is unavailable"}));
    assert!(
        page.contains("<p class=\"view-state\">Totals could not be read: index is unavailable</p>")
    );
}

/// A transfer can have no rows before the next page. Links are supplied
/// calls, independent of any visible cells or raw cursor fields.
#[test]
fn an_empty_transfer_page_still_offers_the_accepted_calls() {
    use crate::protocol::query::paging;
    let call = |label: &str, id: &str, cursor: Option<&str>| command_surface::Next {
        label: label.to_owned(),
        request: command_surface::RunnableRequest {
            cursor: cursor.map(str::to_owned),
            deadline: command_surface::Deadline::None,
            budget_tokens: command_surface::TokenBudget::Tokens(412),
            ..command_surface::RunnableRequest::new(
                "rows",
                json!({"selection":"messages", "fields":["id","cost"], "page_size":2}),
                id,
            )
        },
    };
    let links = [
        call(paging::NEXT, "forward", Some("after &?λ")),
        call(paging::PREVIOUS, "back", Some("before &?λ")),
        call(paging::FIRST, "first", None),
    ];
    let data =
        json!({"unit":"messages","columns":[],"rows":[],"offset":4,"count":9,"next":"different"});
    let page = search("messages", &data, None, &links, &[], "", "").render(&maud::html! {});
    assert!(!page.contains("5–4"), "{page}");
    assert!(!page.contains("different"), "{page}");
    for (label, expected) in [
        ("First", &links[2]),
        ("Previous", &links[1]),
        ("Next", &links[0]),
    ] {
        let path = page
            .split_once(&format!("\">{label}</a>"))
            .unwrap()
            .0
            .rsplit_once("href=\"")
            .unwrap()
            .1
            .replace("&amp;", "&");
        let axum::extract::Query(pairs) =
            axum::extract::Query::<Vec<(String, String)>>::try_from_uri(&path.parse().unwrap())
                .unwrap();
        assert_eq!(
            crate::web::api::get_request(crate::web::line_row(), &pairs).unwrap(),
            expected.request
        );
    }
}

#[test]
fn sources_separate_activity_observations_and_extension_reports() {
    let html = home_over(&json!({
        "origins":[
            {"origin":"external","sessions":2,"newest":polylogue_model::Timestamp::from_unix_ms(60000),"state":"quiet","failed":0,"files":2,"bytes":42,"unrecognized":0},
            {"origin":"unparsed","sessions":0,"newest":polylogue_model::Timestamp::from_unix_ms(120000),"state":"capturing","failed":0,"files":1,"bytes":21,"unrecognized":0}
        ],
        "extensions":{"preview <profile>":{"at_ms":180000,"problems":[],"installed_version":"2","capture_version":"1","version_mismatch":true}}
    }));
    assert!(
        html.contains("unknown</td><td class=\"time\">1970-01-01 00:01"),
        "{html}"
    );
    assert!(html.contains("unparsed") && html.contains("1970-01-01 00:02"));
    assert!(html.contains("preview &lt;profile&gt;") && html.contains("1970-01-01 00:03"));
    assert!(html.contains("<td>2 / 1 (mismatch)</td><td>0</td>"));
    assert!(home_over(&json!({})).contains("Contact unknown"));
}

#[test]
fn only_a_displayed_host_permission_can_be_answered() {
    let answer = command_surface::Answer::ok(json!({"requests":[
        {"session":"codex:one","id":"first","request":{"method":"<review>","params":{"file":"a.txt"}}},
        {"session":"codex:two","id":"second","request":null},
        {"session":"codex:three","error":"host unavailable"}
    ]}));
    let html = permissions(&Listed {
        answer: &answer,
        command: "",
    });
    assert_eq!(html.matches("data-answer").count(), 1, "{html}");
    for text in [
        "&lt;review&gt;",
        "a.txt",
        "value=\"first\"",
        "value=\"codex:one\"",
        "host unavailable",
        "Request details unavailable",
    ] {
        assert!(html.contains(text), "{html}");
    }
}

#[test]
fn a_hosted_question_takes_text_instead_of_granting_permission() {
    let answer = command_surface::Answer::ok(json!({"requests":[
        {"session":"codex:one","id":"one","asks_for_text":true,"request":{"question":"Which branch?"}}
    ]}));
    let html = permissions(&Listed {
        answer: &answer,
        command: "",
    });
    assert!(
        html.contains("Which branch?") && html.contains("textarea name=\"value\""),
        "{html}"
    );
    assert!(!html.contains("Allow once") && !html.contains("Deny"));
}
