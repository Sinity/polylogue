use super::*;
/// The sessions Home lists, and the page size its continuation keeps.
pub const RECENT_SESSIONS: u64 = 30;

/// `/`: the overview bare `polylogue` shows, and the latest sessions.
pub fn home(status: &Value, sessions: &Value) -> Page {
    let mut body = String::from("<h1>Overview</h1><dl class=\"status\">");
    if let Some(store) = status["store"].as_object() {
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
    } else {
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
        let _ = write!(
            body,
            "<div><dt>Archive totals</dt><dd>{}</dd></div>",
            esc(&message)
        );
    }
    body.push_str(
        "</dl><p><a href=\"/search?q=documents\">Browse Documents</a></p><h2>Latest sessions</h2>",
    );
    body.push_str(&rows_or_none(sessions));
    body.push_str(&next_results("sessions", Some(RECENT_SESSIONS), sessions));
    layout("Overview", "", "polylogue", &body).in_section(Section::Home)
}
