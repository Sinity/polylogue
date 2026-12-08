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
    home(status, &section, &section, &section).render(&maud::html! {})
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
    let page = cost(
        "repo:<script>",
        &Listed {
            answer: &usage,
            command: "polylogue -- 'repo:<script> | measure usage'",
        },
        &Listed {
            answer: &failed,
            command: "polylogue -- daily",
        },
        &Listed {
            answer: &failed,
            command: "polylogue -- by-cost",
        },
    )
    .render(&maud::html! {});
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
fn the_overview_shows_an_unknown_status_value_as_unknown_and_zero_as_zero() {
    let status = json!({"store": {"sessions": null, "sessions_physical": 3, "messages": 0, "tool_calls": null}});
    let page = home_over(&status);
    assert!(page.contains(concat!(
        "<div class=\"card\"><div class=\"label\">Sessions</div><div class=\"figure\">unknown</div>",
        "<div class=\"detail\">3 counting subagents and resumes on their own</div></div>"
    )), "{page}");
    assert!(
        page.contains(concat!(
            "<div class=\"card\"><div class=\"label\">Messages</div><div class=\"figure\">0</div>",
            "<div class=\"detail\">unknown tool calls</div></div>"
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

/// A results page says which rows it shows and links the pages around it
/// from the reply's own `offset`, `previous` and `next`; every link keeps
/// the options the listing was asked with.
#[test]
fn result_paging_follows_the_replys_offset_and_cursors() {
    let data = |offset: u64, previous: Value, next: Value| json!({"unit": "messages", "columns": [], "rows": [{}, {}], "count": 9, "offset": offset, "previous": previous, "next": next});
    let asked = Paging {
        page_size: Some(2),
        fields: vec!["id".into(), "cost".into()],
        ..Paging::default()
    };
    // The first page: a range, the way on, no way back.
    let page = search(
        "messages",
        &data(0, Value::Null, json!("c2")),
        &asked,
        "",
        "",
    )
    .render(&maud::html! {});
    assert!(
        page.contains("<span class=\"range\">Rows 1–2</span>"),
        "{page}"
    );
    assert!(
        page.contains("<a rel=\"next\" data-next href=\"/search?q=messages&amp;page_size=2&amp;fields=id&amp;fields=cost&amp;cursor=c2\">Next</a>"),
        "{page}"
    );
    assert!(
        !page.contains(">First</a>") && !page.contains(">Previous</a>"),
        "{page}"
    );
    // A later page: its place, the first page, and both neighbours.
    let third = Paging {
        cursor: Some("c3.sig".into()),
        ..asked.clone()
    };
    let page = search(
        "messages",
        &data(4, json!("c2"), json!("c4")),
        &third,
        "",
        "",
    )
    .render(&maud::html! {});
    assert!(
        page.contains("<span class=\"range\">Rows 5–6</span>"),
        "{page}"
    );
    assert!(page.contains("messages 5–6 of 9"), "{page}");
    assert!(
        page.contains(
            "<a href=\"/search?q=messages&amp;page_size=2&amp;fields=id&amp;fields=cost\">First</a>"
        ),
        "{page}"
    );
    assert!(
        page.contains("<a rel=\"prev\" href=\"/search?q=messages&amp;page_size=2&amp;fields=id&amp;fields=cost&amp;cursor=c2\">Previous</a>"),
        "{page}"
    );
    assert!(
        page.contains("href=\"/search?q=messages&amp;page_size=2&amp;fields=id&amp;fields=cost&amp;cursor=c4\">Next</a>"),
        "{page}"
    );
    // The last page has no way on.
    let page = search(
        "messages",
        &data(8, json!("c4"), Value::Null),
        &third,
        "",
        "",
    )
    .render(&maud::html! {});
    assert!(
        page.contains(">Previous</a>") && !page.contains(">Next</a>"),
        "{page}"
    );
}
