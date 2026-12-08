use super::*;

/// The query the cost page runs for a session scope.
pub fn cost_query(scope: &str) -> String {
    format!("{scope} | measure usage")
}

/// The scope editor, which the page keeps when its measure fails so the
/// scope can be narrowed.
pub fn cost_form(scope: &str) -> String {
    format!(
        "<form action=\"/cost\" method=\"get\"><label for=\"scope\">Session query</label> <input id=\"scope\" name=\"q\" value=\"{}\"> <button>Measure</button></form>",
        esc(scope)
    )
}

/// Usage text is shared with the CLI, including unknown and partial totals.
pub fn cost(scope: &str, data: &Value) -> Page {
    let report = polylogue_render::measures::usage(data);
    let count = |key: &str| {
        data[key]
            .as_u64()
            .map_or_else(|| "unknown".to_owned(), |n| n.to_string())
    };
    let body = format!(
        "<h1>Cost and usage</h1>{}\
         <p>Per-response records at source record time. API-equivalent figures use catalog list prices; tool-reported figures remain separate. Known sums exclude unreported usage and unpriced responses shown below.</p>\
         <p>{} known response records; {} model items excluded because response boundaries are unknown. Independent usage observations are reported separately below.</p><pre>{}</pre><p><a href=\"/search?q={}\">Browse selected sessions</a></p>",
        cost_form(scope),
        count("known_response_messages"),
        count("unknown_boundary_items"),
        esc(&report),
        encode_id(scope)
    );
    layout(
        "Cost and usage",
        "",
        &query_command(&cost_query(scope), false, None),
        &body,
    )
    .in_section(Section::Cost)
}
