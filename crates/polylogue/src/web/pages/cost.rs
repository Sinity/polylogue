use super::*;
/// The sessions the cost page measures when none are named: a recent
/// period, which a measure answers within its deadline, instead of the
/// whole archive.
pub const DEFAULT_SCOPE: &str = "sessions where since:30d";

/// The periods the page offers, each a session query.
const PERIODS: [(&str, &str); 5] = [
    ("7 days", "sessions where since:7d"),
    ("30 days", DEFAULT_SCOPE),
    ("90 days", "sessions where since:90d"),
    ("1 year", "sessions where since:365d"),
    ("All sessions", "sessions"),
];

/// The scope's most expensive sessions: own cost first, unknown cost last.
pub const EXPENSIVE: Listing = Listing {
    query: String::new(),
    page_size: 10,
    fields: &[
        "id",
        "title",
        "cost",
        "subagent_cost",
        "cost_complete",
        "last_active",
    ],
};

/// The queries the cost page runs for a session scope: its usage, which
/// groups by model; its cost by logical day; its sessions by cost.
pub fn cost_queries(scope: &str) -> [String; 3] {
    [
        format!("{scope} | measure usage"),
        format!("{scope} | measure daily:api_cost"),
        format!("{scope} | sort by cost desc"),
    ]
}
/// The period the scope names, for the title.
fn period(scope: &str) -> &str {
    PERIODS
        .iter()
        .find(|(_, query)| *query == scope)
        .map_or(scope, |(label, _)| match *label {
            "All sessions" => "all sessions",
            label => label,
        })
}
/// The period links and the scope editor. The page keeps them when a
/// measure fails, so the scope can be narrowed.
fn controls(scope: &str) -> String {
    let mut controls = String::from("<nav class=\"paging\" aria-label=\"Period\">");
    for (label, query) in PERIODS {
        let current = if query == scope {
            " aria-current=\"true\""
        } else {
            ""
        };
        let _ = write!(
            controls,
            "<a href=\"/cost?q={}\"{current}>{label}</a>",
            encode_id(query)
        );
    }
    let _ = write!(
        controls,
        "</nav><form action=\"/cost\" method=\"get\"><label for=\"scope\">Session query</label> <input id=\"scope\" name=\"q\" value=\"{}\"> <button>Measure</button></form>\
         <p class=\"meta\">Group by <a href=\"#by-day\">day</a> · <a href=\"#by-model\">model</a> · <a href=\"#most-expensive-sessions\">session</a></p>",
        esc(scope)
    );
    controls
}
/// A known sum of nano-dollars as dollars; unknown when there is none.
fn dollars(known: &Value) -> String {
    known["nusd"]
        .as_i64()
        .map_or_else(|| "unknown".to_owned(), polylogue_model::money::usd_display)
}
/// The figures the page leads with: the known cost and how much of the
/// scope it covers, what is unknown, and the prices used.
fn cards(data: &Value) -> String {
    let api = &data["api_cost"];
    let count = |value: &Value| {
        value
            .as_u64()
            .map_or_else(|| "unknown".to_owned(), |n| n.to_string())
    };
    let mut cards = String::from("<section class=\"cards\" aria-label=\"Cost\">");
    cards.push_str(&card(
        "Known cost",
        &dollars(&api["known"]),
        &format!(
            "API-equivalent · {} responses priced in {} sessions",
            count(&api["priced_messages"]),
            count(&data["sessions"])
        ),
    ));
    cards.push_str(&card(
        "Unknown",
        &format!("{} responses", count(&api["unpriced_messages"])),
        &format!(
            "no price or no recorded usage · {} model items with unknown response boundaries",
            count(&data["unknown_boundary_items"])
        ),
    ));
    cards.push_str(&card(
        "Price table",
        data["price_catalog"].as_str().unwrap_or("unknown"),
        "catalog list prices",
    ));
    cards.push_str("</section>");
    cards
}
/// The known API-equivalent cost of each logical day, each day linking to
/// its page.
fn by_day(data: &Value) -> String {
    let days = data["days"].as_array().map_or(&[][..], Vec::as_slice);
    if days.is_empty() {
        return "<p>No recorded cost in this period.</p>".into();
    }
    let mut table = String::from(
        "<table class=\"results\"><thead><tr><th scope=\"col\">day</th><th scope=\"col\">API-equivalent, known</th></tr></thead><tbody>",
    );
    for day in days {
        let (Some(date), cost) = (day[0].as_str(), day[1].as_i64()) else {
            continue;
        };
        let cost = cost.map_or_else(|| "unknown".to_owned(), polylogue_model::money::usd_display);
        let _ = write!(
            table,
            "<tr><td><a href=\"/day/{}\">{}</a></td><td>{}</td></tr>",
            encode_id(date),
            esc(date),
            esc(&cost)
        );
    }
    table.push_str("</tbody></table>");
    if data["incomplete"] == true {
        table.push_str(
            "<p class=\"meta\">Known values only: a response without recorded usage, a price or a time is in no day.</p>",
        );
    }
    table
}
/// Each model's responses, tokens and known cost.
fn by_model(data: &Value) -> String {
    let models = data["by_model"].as_array().map_or(&[][..], Vec::as_slice);
    if models.is_empty() {
        return String::new();
    }
    let tokens = |model: &Value, kind: &str| {
        model["tokens"][kind]["tokens"]
            .as_u64()
            .map_or_else(|| "–".to_owned(), |n| n.to_string())
    };
    let mut table = String::from(
        "<table class=\"results\"><thead><tr><th scope=\"col\">model</th><th scope=\"col\">responses</th><th scope=\"col\">input</th><th scope=\"col\">output</th><th scope=\"col\">cache read</th><th scope=\"col\">cache write</th><th scope=\"col\">cost, known</th></tr></thead><tbody>",
    );
    for model in models {
        let _ = write!(
            table,
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            esc(model["model"].as_str().unwrap_or("(not recorded)")),
            model["messages"]
                .as_u64()
                .map_or_else(|| "unknown".to_owned(), |n| n.to_string()),
            tokens(model, "input"),
            tokens(model, "output"),
            tokens(model, "cached_input"),
            tokens(model, "cache_write"),
            esc(&dollars(&model["api_cost"]["known"]))
        );
    }
    table.push_str("</tbody></table>");
    table
}
/// Cost and usage for a session scope, in the order of its baseline
/// (docs/web.md, visual baselines): the figures, by day, by model, the most
/// expensive sessions. The usage report is the command line's, with its
/// unknown and partial totals. The panels answer [`cost_queries`], each
/// shown by itself.
pub fn cost(scope: &str, usage: &Panel<'_>, daily: &Panel<'_>, expensive: &Panel<'_>) -> String {
    let queries = cost_queries(scope);
    let line = |query: &str| {
        format!(
            "<p class=\"meta\"><code>{}</code></p>",
            esc(&query_command(query, false, None))
        )
    };
    let mut body = format!("<h1>Cost · {}</h1>{}", esc(period(scope)), controls(scope));
    body.push_str(&usage.details);
    if let Some(data) = usage.value {
        body.push_str(&cards(data));
    }
    body.push_str(&daily.section("By day", |data| {
        format!("{}{}", by_day(data), line(&queries[1]))
    }));
    if let Some(data) = usage.value {
        let _ = write!(
            body,
            "<section class=\"panel\" id=\"by-model\"><h2>By model</h2>{}\
             <p>Per-response records at source record time. API-equivalent figures use catalog list prices; tool-reported figures remain separate. Known sums exclude unreported usage and unpriced responses shown below.</p>\
             <pre>{}</pre>{}</section>",
            by_model(data),
            esc(&polylogue_render::measures::usage(data)),
            line(&queries[0])
        );
    }
    body.push_str(&expensive.section("Most expensive sessions", |sessions| {
        EXPENSIVE_ROWS(&queries[2], sessions)
    }));
    let _ = write!(
        body,
        "<p><a href=\"/search?q={}\">Browse selected sessions</a></p>",
        encode_id(scope)
    );
    layout(
        "Cost and usage",
        "",
        &query_command(&queries[0], false, None),
        &body,
    )
}
/// The most expensive sessions' table and its continuation.
#[allow(non_snake_case)]
fn EXPENSIVE_ROWS(query: &str, sessions: &Value) -> String {
    Listing {
        query: query.to_owned(),
        ..EXPENSIVE
    }
    .rows(sessions)
}
