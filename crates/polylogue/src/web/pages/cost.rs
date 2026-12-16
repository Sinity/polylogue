use super::*;

/// The sessions Cost measures when no scope is given.
pub const DEFAULT_SCOPE: &str = "sessions where since:30d";
/// How many of the most expensive sessions the view lists before its link
/// to the rest, and the columns it lists them with.
pub const MOST_EXPENSIVE: u64 = 10;
pub const EXPENSIVE_FIELDS: [&str; 5] = ["id", "title", "last_active", "cost", "tree_cost"];

/// The queries Cost shows for a session scope, in its order: usage, known
/// cost by day, and the sessions by cost.
pub fn cost_queries(scope: &str) -> [String; 3] {
    [
        format!("{scope} | measure usage"),
        format!("{scope} | measure daily:api_cost"),
        format!("{scope} | sort by cost desc"),
    ]
}

/// The scope editor and the periods, which the page keeps when a measure
/// fails so the scope can be narrowed.
pub fn cost_form(scope: &str) -> String {
    let mut form = String::from("<nav class=\"periods\" aria-label=\"Period\">");
    for (label, period) in [
        ("7 days", "sessions where since:7d"),
        ("30 days", "sessions where since:30d"),
        ("90 days", "sessions where since:90d"),
        ("all", "sessions"),
    ] {
        let current = if period == scope {
            " aria-current=\"page\""
        } else {
            ""
        };
        write!(
            form,
            "<a href=\"/cost?q={}\"{current}>{label}</a>",
            encode_id(period)
        )
        .expect("writing to a String");
    }
    write!(
        form,
        "</nav><form class=\"scope\" action=\"/cost\" method=\"get\"><label for=\"scope\">Session query</label> <input id=\"scope\" name=\"q\" value=\"{}\"> <button>Measure</button></form>",
        esc(scope)
    ).expect("writing to a String");
    form
}

/// One part of the view: its heading, what its answer says (a failure stays
/// in its own part), its figures and its command line.
fn part(title: &str, listed: &Listed<'_>, figures: impl FnOnce(&Value) -> String) -> String {
    let mut body = format!(
        "<section class=\"home-section\"><h2>{}</h2>{}",
        esc(title),
        answer_content(&[(listed.answer, listed.command)])
    );
    if let Some(value) = listed.answer.value() {
        body.push_str(&figures(&value["reply"]));
    }
    body.push_str(&search::section_links(&listed.answer.envelope.next));
    write!(
        body,
        "<p class=\"meta\"><code>{}</code></p></section>",
        esc(listed.command)
    )
    .expect("writing to a String");
    body
}

/// `/cost`: usage and cost of a session scope, by model, by day and by
/// session. The figures and their words are the shared measure renderer's,
/// including unknown and partial totals; the text view is kept beside them.
pub fn cost(scope: &str, usage: &Listed<'_>, daily: &Listed<'_>, expensive: &Listed<'_>) -> Page {
    let queries = cost_queries(scope);
    let mut body = format!(
        "<h1 class=\"summary\">Cost <span class=\"for\">of</span> <code>{}</code></h1>{}",
        esc(scope),
        cost_form(scope)
    );
    // The usage measure is the view's own answer: its details stand above
    // the view, and its failure is the view's.
    if let Some(value) = usage.answer.value() {
        let data = &value["reply"]["data"];
        write!(
            body,
            "{}<details class=\"as-text\"><summary>As the command line prints it</summary><pre>{}</pre></details><p class=\"meta\"><code>{}</code></p>",
            polylogue_render::measures::usage_html(data).into_string(),
            esc(&polylogue_render::measures::usage(data)),
            esc(usage.command)
        ).expect("writing to a String");
    }
    body.push_str(&part("By day", daily, |reply| {
        polylogue_render::measures::daily_html(&reply["data"]).into_string()
    }));
    // Its continuation is the same query and columns as a search, read from
    // its start without the preview's limit.
    let columns: String = EXPENSIVE_FIELDS
        .iter()
        .map(|field| format!("&amp;fields={}", encode_id(field)))
        .collect();
    body.push_str(&part("Most expensive sessions", expensive, |reply| {
        format!(
            "{}<p class=\"meta\"><a href=\"/search?q={}{columns}\">All sessions by cost</a></p>",
            rows_or_none(reply),
            encode_id(&queries[2])
        )
    }));
    write!(
        body,
        "<p class=\"meta\"><a href=\"/search?q={}\">Browse selected sessions</a></p>",
        encode_id(scope)
    )
    .expect("writing to a String");
    layout("Cost", "", usage.command, &body).in_section(Section::Cost)
}
