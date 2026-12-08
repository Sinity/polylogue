use super::*;

/// Home's latest sessions: when, which, what, how long and what it cost.
pub const HOME_SESSIONS: Listing = Listing {
    query: String::new(),
    page_size: 30,
    fields: &["last_active", "id", "title", "messages", "cost", "repo"],
};
/// Home's latest notes: when, what kind, the text, who wrote it and about what.
pub const HOME_NOTES: Listing = Listing {
    query: String::new(),
    page_size: 5,
    fields: &[
        "created_at",
        "kind",
        "value",
        "author",
        "about",
        "reference",
    ],
};
impl Listing {
    fn of(&self, query: &str) -> Self {
        Self {
            query: query.to_owned(),
            ..*self
        }
    }
}

/// A count of `status["store"]`, when it is known.
fn count(status: &Value, key: &str) -> Option<u64> {
    status["store"][key].as_u64()
}

/// The page's title line: the archive's size and its last activity, the
/// newest session's own time.
fn title(status: Option<&Value>, sessions: Option<&Value>) -> String {
    let mut parts = vec!["Polylogue".to_owned()];
    if let Some(sessions) = status.and_then(|status| count(status, "sessions")) {
        parts.push(format!("{sessions} sessions"));
    }
    if let Some(last) = sessions.and_then(|sessions| sessions["rows"][0]["last_active"].as_str())
        && let Some(minute) = last.get(..16)
    {
        parts.push(format!("last activity {}", minute.replace('T', " ")));
    }
    parts.join(" · ")
}

/// The archive's state in one line: whether it is up to date and where its
/// sessions come from, or why its totals cannot be shown.
fn status_line(status: &Value) -> String {
    if !status["store"].is_object() {
        let message = if let Some(error) = status["totals_error"].as_str() {
            format!("Totals could not be read: {error}")
        } else if let Some(words) = serde_json::from_value::<crate::protocol::status::FiguresFrom>(
            status["figures_from"].clone(),
        )
        .ok()
        .and_then(|from| from.words())
        {
            // The status reply's own wording, as the CLI view and --line show it.
            let mut message = words.to_owned();
            message[..1].make_ascii_uppercase();
            format!("{message}.")
        } else {
            "Archive totals are unavailable.".to_owned()
        };
        return format!("<p class=\"status-line\">{}</p>", esc(&message));
    }
    let mut parts = vec!["daemon running".to_owned()];
    match status["caught_up"].as_bool() {
        Some(true) => parts.push("up to date".into()),
        Some(false) => parts.push("catching up".into()),
        None => {}
    }
    let sources: Vec<String> = status["origins"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|origin| {
            Some(format!(
                "{} {}",
                origin["origin"].as_str()?,
                origin["sessions"].as_u64()?
            ))
        })
        .collect();
    if !sources.is_empty() {
        parts.push(format!("sources: {}", sources.join(" · ")));
    }
    format!("<p class=\"status-line\">{}</p>", esc(&parts.join(" · ")))
}

/// The figures Home leads with, from the status reply: what the archive
/// holds, and what is waiting or running now.
fn cards(status: &Value) -> String {
    if !status["store"].is_object() {
        return String::new();
    }
    let known = |value: Option<u64>| value.map_or_else(|| "unknown".to_owned(), |n| n.to_string());
    let mut cards = String::from("<section class=\"cards\" aria-label=\"Archive\">");
    cards.push_str(&card(
        "Sessions",
        &known(count(status, "sessions")),
        &format!(
            "{} counting subagents and continuations",
            known(count(status, "sessions_physical"))
        ),
    ));
    cards.push_str(&card(
        "Messages",
        &known(count(status, "messages")),
        &format!("{} tool calls", known(count(status, "tool_calls"))),
    ));
    cards.push_str(&card(
        "Waiting on you · running",
        &format!(
            "{} · {}",
            known(status["running"]["waiting"].as_u64()),
            known(
                status["running"]["sessions"]
                    .as_array()
                    .map(|live| live.len() as u64)
            )
        ),
        "<a href=\"/search?q=waiting\">waiting</a> · <a href=\"/search?q=running\">running</a>",
    ));
    if let Some(notices) = status["notices"]["last_day"].as_u64().filter(|n| *n > 0) {
        cards.push_str(&card(
            "Notices",
            &notices.to_string(),
            "<a href=\"/search?q=notices\">in the last day</a>",
        ));
    }
    cards.push_str("</section>");
    cards
}

/// Where the archive's sessions come from, then every figure of the status
/// reply's store for someone who wants them.
fn status_section(status: &Value) -> String {
    let mut body = String::from("<section class=\"panel\" id=\"status\"><h2>Status</h2>");
    if let Some(origins) = status["origins"].as_array().filter(|rows| !rows.is_empty()) {
        body.push_str(
            "<table class=\"results\"><thead><tr><th scope=\"col\">source</th><th scope=\"col\">sessions</th><th scope=\"col\">last active</th></tr></thead><tbody>",
        );
        for origin in origins {
            let name = origin["origin"].as_str().unwrap_or("unknown");
            let _ = write!(
                body,
                "<tr><td><a href=\"/search?q={}\">{}</a></td><td>{}</td><td>{}</td></tr>",
                encode_id(&format!("sessions where origin:{name}")),
                esc(name),
                origin["sessions"]
                    .as_u64()
                    .map_or_else(|| "unknown".to_owned(), |n| n.to_string()),
                esc(origin["newest_active"].as_str().unwrap_or("unknown"))
            );
        }
        body.push_str("</tbody></table>");
    }
    if let Some(store) = status["store"].as_object() {
        body.push_str(
            "<details class=\"archive-details\"><summary>Archive details</summary><dl class=\"status\">",
        );
        for (k, v) in store {
            let shown = match v {
                Value::Null => "unknown".to_owned(),
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            let _ = write!(
                body,
                "<div><dt>{}</dt><dd>{}</dd></div>",
                esc(&k.replace('_', " ")),
                esc(&shown)
            );
        }
        body.push_str("</dl></details>");
    }
    body.push_str("</section>");
    body
}

/// `/`, in the order of its baseline (docs/web.md, visual baselines): the
/// archive in a title and a line, its figures, the latest sessions, the
/// latest notes, then where it all comes from. Each part is its own panel.
pub fn home(status: &Panel<'_>, sessions: &Panel<'_>, notes: &Panel<'_>) -> String {
    let mut body = format!("<h1>{}</h1>", esc(&title(status.value, sessions.value)));
    body.push_str(&status.details);
    if let Some(status) = status.value {
        body.push_str(&status_line(status));
        body.push_str(&cards(status));
    }
    body.push_str(&sessions.section("Recent sessions", |sessions| {
        HOME_SESSIONS.of("sessions").rows(sessions)
    }));
    body.push_str(&notes.section("Recent notes", |notes| {
        HOME_NOTES.of("annotations").rows(notes)
    }));
    if let Some(status) = status.value {
        body.push_str(&status_section(status));
    }
    body.push_str(
        "<p><a href=\"/day\">Today</a> · <a href=\"/search?q=documents\">Browse documents</a></p>",
    );
    layout("Overview", "", "polylogue", &body)
}
