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
    format!(
        "<h1 class=\"summary\">Cost <span class=\"for\">of</span> <code>{}</code></h1>{form}",
        esc(scope)
    )
}

pub fn cost_part(index: usize, scope: &str, listed: &Listed<'_>) -> String {
    match index {
        0 => part("Usage", listed, |reply| {
            let data = &reply["data"];
            format!(
                "{}<details class=\"as-text\"><summary>As the command line prints it</summary><pre>{}</pre></details>",
                polylogue_render::measures::usage_html(data).into_string(),
                esc(&polylogue_render::measures::usage(data))
            )
        }),
        1 => part("By day", listed, |reply| {
            polylogue_render::measures::daily_html(&reply["data"]).into_string()
        }),
        2 => {
            let columns: String = EXPENSIVE_FIELDS
                .iter()
                .map(|field| format!("&amp;fields={}", encode_id(field)))
                .collect();
            let sessions = part("Most expensive sessions", listed, |reply| {
                format!(
                    "{}<p class=\"meta\"><a href=\"/search?q={}{columns}\">All sessions by cost</a></p>",
                    rows_or_none(reply, &listed.answer.envelope.notes),
                    encode_id(&cost_queries(scope)[2])
                )
            });
            format!(
                "{sessions}<p class=\"meta\"><a href=\"/search?q={}\">Browse selected sessions</a></p>",
                encode_id(scope)
            )
        }
        _ => status_strip(listed.answer).into_string(),
    }
}
