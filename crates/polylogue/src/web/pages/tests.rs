use super::*;
use serde_json::json;

#[test]
fn partial_cost_and_unknown_denominators_match_cli_accounting() {
    let report = json!({
        "messages": null, "sessions": 2,
        "tokens": {"input": {"tokens": 40, "unknown_messages": 1, "response_total_unknown": true}},
        "api_cost": {"known": {"nusd": 1_250_000_000_i64, "usd": 1.25}, "priced_messages": 1, "unpriced_messages": 1, "response_total_unknown": true},
        "reported_cost": {"known": null, "unpriced_messages": 2},
        "by_model": [], "price_catalog": "synthetic"
    });
    let daily = json!({"days": [["2026-10-01", 1_250_000_000_i64], ["2026-10-02", null]], "incomplete": true});
    let page = cost(
        "repo:<script>",
        &Panel::answered(&report),
        &Panel::answered(&daily),
    );
    assert!(page.contains(
        "unknown responses in 2 sessions · input 40 known + unknown response usage · cached 0"
    ));
    assert!(page.contains(
        "API-equivalent $1.25 known + unknown response usage · tool-reported unknown (2 unpriced)"
    ));
    assert!(!page.contains("repo:<script>"));
    assert!(page.contains("repo:&lt;script&gt;"));
    // Cost by logical day: each day links to its page, and an unknown day
    // is unknown, never zero.
    assert!(
        page.contains(concat!(
            "<tr><td><a href=\"/day/2026-10-01\">2026-10-01</a></td><td>$1.25</td></tr>",
            "<tr><td><a href=\"/day/2026-10-02\">2026-10-02</a></td><td>unknown</td></tr>"
        )),
        "{page}"
    );
    assert!(page.contains("Known values only"), "{page}");
}

#[test]
fn cost_measures_a_recent_period_by_default_and_offers_the_others() {
    assert_eq!(
        cost_queries(DEFAULT_SCOPE),
        [
            "sessions where since:30d | measure usage",
            "sessions where since:30d | measure daily:api_cost"
        ]
    );
    let empty = json!({});
    let page = cost(
        DEFAULT_SCOPE,
        &Panel::answered(&empty),
        &Panel::answered(&empty),
    );
    assert!(
        page.contains(concat!(
            "<nav class=\"paging\" aria-label=\"Period\">",
            "<a href=\"/cost?q=sessions%20where%20since%3A7d\">7 days</a>",
            "<a href=\"/cost?q=sessions%20where%20since%3A30d\" aria-current=\"true\">30 days</a>",
            "<a href=\"/cost?q=sessions%20where%20since%3A90d\">90 days</a>",
            "<a href=\"/cost?q=sessions%20where%20since%3A365d\">1 year</a>",
            "<a href=\"/cost?q=sessions\">All sessions</a></nav>"
        )),
        "{page}"
    );
}

/// An answer that failed as a read past its deadline does.
fn late() -> command_surface::Answer<Value> {
    command_surface::Answer::error(
        crate::protocol::store_failure(&polylogue_store::StoreError::ReadDeadlineExceeded)
            .with_hint("rerun with `--deadline none`, or narrow to one session"),
    )
}

#[test]
fn a_failed_panel_says_so_in_its_place_and_the_others_are_shown() {
    let failed = late();
    let usage = json!({"sessions": 2, "by_model": [], "price_catalog": "synthetic"});
    let page = cost(
        DEFAULT_SCOPE,
        &Panel::answered(&usage),
        &Panel::of(
            &failed,
            "polylogue -- 'sessions where since:30d | measure daily:api_cost'",
            |value| value,
        ),
    );
    // The usage report, the period links and the scope editor are all there.
    assert!(page.contains("<h2>Usage, by model</h2>"), "{page}");
    assert!(page.contains("prices: synthetic"), "{page}");
    assert!(page.contains("aria-label=\"Period\""), "{page}");
    assert!(
        page.contains("name=\"q\" value=\"sessions where since:30d\""),
        "{page}"
    );
    // The failed section keeps its heading and says what failed and how to ask again.
    assert!(
        page.contains(concat!(
            "<section class=\"panel\"><h2>By day</h2><section class=\"answer-details\" aria-label=\"Answer details\"><div class=\"error\" role=\"alert\">",
            "<p><strong>This section could not be read</strong></p>",
            "<p><code>deadline_exceeded</code></p><p>the read deadline was exceeded</p>",
            "<p>rerun with `--deadline none`, or narrow to one session</p>",
            "<p>Command: <code>polylogue -- 'sessions where since:30d | measure daily:api_cost'</code></p></div></section></section>"
        )),
        "{page}"
    );
    assert_eq!(page.matches("role=\"alert\"").count(), 1, "{page}");

    // Home: sessions that could not be listed leave the archive's line and
    // its details in place.
    let status = json!({"store": {"sessions": 4, "messages": 70, "tool_calls": 37, "documents": 0}, "caught_up": true});
    let page = home(
        &Panel::answered(&status),
        &Panel::of(&failed, "polylogue --page-size 30 -- sessions", |value| {
            value
        }),
    );
    assert!(
        page.contains("<p class=\"status-line\">4 sessions · 70 messages · 37 tool calls · 0 documents · up to date</p>"),
        "{page}"
    );
    assert!(
        page.contains("<h2>Latest sessions</h2><section class=\"answer-details\" aria-label=\"Answer details\"><div class=\"error\" role=\"alert\">"),
        "{page}"
    );
    assert!(
        page.contains("<details class=\"archive-details\">"),
        "{page}"
    );

    // Day: the usage section fails by itself.
    let rows = json!({"columns": [], "rows": []});
    let date: jiff::civil::Date = "2026-10-08".parse().unwrap();
    let page = day(
        date,
        Some(date),
        &[
            Panel::answered(&rows),
            Panel::of(&failed, "polylogue -- usage", |value| value),
            Panel::answered(&rows),
            Panel::answered(&rows),
        ],
    );
    for heading in [
        "Sessions",
        "Usage during the day",
        "Messages by day in 2026-10",
        "This day in other years",
    ] {
        assert!(
            page.contains(&format!("<h2>{heading}</h2>")),
            "{heading}: {page}"
        );
    }
    assert_eq!(page.matches("role=\"alert\"").count(), 1, "{page}");
    assert!(
        page.contains("<a href=\"/day/2026-10-31\">2026-10-31</a>"),
        "{page}"
    );
}

#[test]
fn home_leads_with_the_archive_in_a_line_and_its_latest_sessions() {
    let status = json!({
        "store": {"sessions": 4, "messages": 70, "tool_calls": 37, "documents": 0, "stored_bytes": 68776, "parse_states": {"done": 7}},
        "caught_up": false,
    });
    let sessions = json!({
        "columns": [{"name": "id", "kind": "text", "reference": "session"}],
        "rows": [{"id": "claude-code:s1"}],
        "count": 1,
    });
    let page = home(&Panel::answered(&status), &Panel::answered(&sessions));
    let at = |text: &str| page.find(text).unwrap_or_else(|| panic!("{text}: {page}"));
    let line = at(
        "<p class=\"status-line\">4 sessions · 70 messages · 37 tool calls · 0 documents · catching up</p>",
    );
    let sessions = at("<h2>Latest sessions</h2>");
    let row = at("href=\"/s/claude-code%3As1\"");
    let details = at("<details class=\"archive-details\"><summary>Archive details</summary>");
    assert!(line < sessions && sessions < row && row < details, "{page}");
    // The store's figures stay available, closed, below the sessions.
    assert!(at("<div><dt>stored bytes</dt><dd>68776</dd></div>") > details);
    assert!(page.contains("<a href=\"/day\">Today</a>"), "{page}");
}

#[test]
fn a_day_offers_its_neighbours_today_and_a_date_and_leaves_itself_out_of_other_years() {
    let date: jiff::civil::Date = "2026-10-08".parse().unwrap();
    assert_eq!(
        day_queries(date)[3],
        "sessions where month_day:10-08 (until:2026-10-07 OR since:2026-10-09)"
    );
    let rows = json!({"columns": [], "rows": []});
    let panels = || [(); 4].map(|()| Panel::answered(&rows));
    let page = day(date, Some("2026-12-08".parse().unwrap()), &panels());
    assert!(
        page.contains(concat!(
            "<nav class=\"paging\" aria-label=\"Days\"><a href=\"/day/2026-10-07\">Previous day</a> ",
            "<a href=\"/day/2026-10-09\">Next day</a> <a href=\"/day\">Today</a> ",
            "<form method=\"get\" action=\"/day\"><label>Go to day <input type=\"date\" name=\"date\" value=\"2026-10-08\" required></label> <button>Go</button></form></nav>"
        )),
        "{page}"
    );
    // On today's page, Today is where the reader is, not a link.
    let page = day(date, Some(date), &panels());
    assert!(
        page.contains("<span aria-current=\"date\">Today</span>"),
        "{page}"
    );
}

#[test]
fn identical_cell_text_links_only_by_its_column_reference() {
    let id = "same:opaque";
    let data = json!({"columns":[
        {"name":"session","kind":"text","reference":"session"},
        {"name":"document","kind":"text","reference":"document"},
        {"name":"message","kind":"text","reference":"message"},
        {"name":"annotation","kind":"text","reference":"annotation"},
        {"name":"id","kind":"text"}],
        "rows":[{"session":id,"document":id,"message":id,"annotation":id,"id":id}],"count":1});
    let page = results_table(&data).unwrap();
    assert_eq!(page.matches("href=\"/s/same%3Aopaque\"").count(), 1);
    assert_eq!(page.matches("href=\"/d/same%3Aopaque\"").count(), 1);
    assert_eq!(page.matches("<td>same:opaque</td>").count(), 1);
    assert_eq!(page.matches("href=\"/m/same%3Aopaque\"").count(), 1);
    assert_eq!(page.matches("href=\"/a/same%3Aopaque\"").count(), 1);
    assert!(!page.contains("dedicated readers are unavailable"));
    let old = json!({"unit":"sessions","shape":"rows","columns":[{"name":"id","kind":"text"}],"rows":[{"id":id}],"count":1});
    assert!(
        !results_table(&old).unwrap().contains("href="),
        "columns without references must not be guessed"
    );
}

#[test]
fn layout_uses_the_shared_frame_and_shows_direction_controls_as_text() {
    let output = layout(
        "Title\u{202e}",
        "query",
        "polylogue status",
        "<p>escaped body</p>",
    );
    assert!(output.contains("/assets/shell.js"));
    assert!(output.contains("/assets/tokens.css"));
    assert!(output.contains("/assets/theme.css"));
    assert!(!output.contains('\u{202e}'));
    assert!(output.contains("Title\\u{202e}"));
    assert!(auth().contains("/assets/auth.js"));
}

#[test]
fn the_overview_explains_unavailable_totals() {
    let (status, sessions) = (json!({"store": null}), json!(null));
    let page = home(&Panel::answered(&status), &Panel::answered(&sessions));
    assert!(page.contains("<p class=\"status-line\">Archive totals are unavailable.</p>"));
}

#[test]
fn the_overview_shows_an_unknown_status_value_as_unknown_and_zero_as_zero() {
    let status = json!({"store": {"search_pending": null, "messages": 0}});
    let sessions = json!(null);
    let page = home(&Panel::answered(&status), &Panel::answered(&sessions));
    assert!(page.contains("<div><dt>search pending</dt><dd>unknown</dd></div>"));
    assert!(page.contains("<div><dt>messages</dt><dd>0</dd></div>"));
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
        let sessions = json!(null);
        let page = home(&Panel::answered(&status), &Panel::answered(&sessions));
        assert!(page.contains(&format!("<p class=\"status-line\">{expected}</p>")));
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
    let page = search("messages", &data("c4"), &third, "");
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
    let page = search("messages", &data("c5"), &stranded, "");
    assert!(
        page.contains(">First</a>") && !page.contains(">Previous</a>"),
        "{page}"
    );
    // A continued page that came without its offset names no range.
    let unplaced = Paging {
        before: 0,
        ..stranded.clone()
    };
    assert!(!search("messages", &data("c5"), &unplaced, "").contains("class=\"range\""));
    // A section's continuation keeps the options its cursor was issued with.
    assert_eq!(
        next_results("sessions", Some(30), &data("c2")),
        "<nav class=\"paging\" aria-label=\"Result pages\"><a rel=\"next\" data-next href=\"/search?q=sessions&amp;why=false&amp;page_size=30&amp;cursor=c2&amp;before=2\">Next</a></nav>"
    );
}
