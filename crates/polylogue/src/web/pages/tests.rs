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

#[test]
fn the_overview_explains_unavailable_totals() {
    let page = home_over(&json!({"store": null}));
    assert!(
        page.contains(
            "<p class=\"view-state\">Archive totals: Archive totals are unavailable.</p>"
        )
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
fn the_overview_names_unreadable_and_unread_totals() {
    for (status, expected) in [
        (
            json!({"store":null,"totals_error":"index is unavailable"}),
            "Totals could not be read: index is unavailable",
        ),
        (
            json!({"store":null,"figures_from":{"kind":"not_read_yet","since":"start"}}),
            "Figures not read yet since the daemon started.",
        ),
    ] {
        let page = home_over(&status);
        assert!(page.contains(&format!(
            "<p class=\"view-state\">Archive totals: {expected}</p>"
        )));
    }
}

#[test]
fn result_paging_carries_the_way_back_and_bounds_it() {
    let data = |next: &str| json!({"columns": [], "rows": [{}, {}], "next": next});
    let first = Paging::default();
    let second = first.next("messages", &data("c2"), 2).unwrap();
    assert_eq!(second, "/search?q=messages&cursor=c2&before=2");
    let second = Paging::from_pairs(&[
        ("q".into(), "messages".into()),
        ("cursor".into(), "c2".into()),
        ("before".into(), "2".into()),
    ]);
    let third = second.next("messages", &data("c3.sig"), 2).unwrap();
    assert_eq!(third, "/search?q=messages&cursor=c3.sig&back=2.c2&before=4");
    let third = Paging {
        cursor: Some("c3.sig".into()),
        back: vec!["2.c2".into()],
        before: 4,
        ..Paging::default()
    };
    let page = search("messages", &data("c4"), &third, "", "").render(&maud::html! {});
    assert!(
        page.contains("<span class=\"range\">Rows 5–6</span>"),
        "{page}"
    );
    assert!(
        page.contains("<a href=\"/search?q=messages\">First</a>"),
        "{page}"
    );
    assert!(
        page.contains(
            "<a rel=\"prev\" href=\"/search?q=messages&amp;cursor=c2&amp;before=2\">Previous</a>"
        ),
        "{page}"
    );
    assert!(
        page.contains("href=\"/search?q=messages&amp;cursor=c4&amp;back=2.c2&amp;back=4.c3.sig&amp;before=6\">Next</a>"),
        "{page}"
    );
    // A trail longer than a URL should carry drops its oldest pages, and
    // the page that then has no way back says so by offering only First.
    let long = "x".repeat(7_000);
    let deep = Paging {
        cursor: Some(long.clone()),
        back: vec![format!("2.{long}")],
        before: 4,
        ..Paging::default()
    };
    let next = Paging::from_pairs(
        &deep
            .next("messages", &data("c9"), 2)
            .unwrap()
            .split_once('?')
            .unwrap()
            .1
            .split('&')
            .map(|pair| {
                let (name, value) = pair.split_once('=').unwrap();
                (name.to_owned(), value.to_owned())
            })
            .collect::<Vec<_>>(),
    );
    assert_eq!(next.back, [format!("4.{long}")]);
    assert!(next.cut);
    let stranded = Paging {
        cursor: Some("c".into()),
        cut: true,
        before: 8,
        ..Paging::default()
    };
    let page = search("messages", &data("c5"), &stranded, "", "").render(&maud::html! {});
    assert!(
        page.contains(">First</a>") && !page.contains(">Previous</a>"),
        "{page}"
    );
    // A continued page that came without its offset names no range.
    let unplaced = Paging {
        before: 0,
        ..stranded.clone()
    };
    assert!(
        !search("messages", &data("c5"), &unplaced, "", "")
            .render(&maud::html! {})
            .contains("class=\"range\"")
    );
    // A section's continuation keeps the options its cursor was issued with.
    assert_eq!(
        next_results("sessions", Some(30), &data("c2")),
        "<nav class=\"paging\" aria-label=\"Result pages\"><a rel=\"next\" data-next href=\"/search?q=sessions&amp;page_size=30&amp;cursor=c2&amp;before=2\">Next</a></nav>"
    );
}
