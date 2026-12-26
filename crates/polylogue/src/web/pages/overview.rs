use super::*;
use crate::protocol::status::{Headline, RunningSessions, Store};
use polylogue_store::read::OriginSessions;

/// The sessions Home lists, and the page size its continuation keeps.
pub const RECENT_SESSIONS: u64 = 30;
/// The built-in saved queries Home shows, as bare `polylogue` does.
pub const WAITING: &str = "query:waiting";
pub const RUNNING: &str = "query:running";
pub const RECENT: &str = "query:recent";

/// One section's listing: what its request answered and the command line
/// that repeats it.
pub struct Listed<'a> {
    pub answer: &'a command_surface::Answer<Value>,
    pub command: &'a str,
}

/// One section of the status reply as its declared type; absent when the
/// reply has none.
pub(super) fn status_part<T: serde::de::DeserializeOwned>(status: &Value, name: &str) -> Option<T> {
    serde_json::from_value(status.get(name)?.clone()).ok()
}

fn card(label: &str, figure: impl ToString, detail: &str) -> String {
    format!(
        "<div class=\"card\"><div class=\"label\">{}</div><div class=\"figure\">{}</div><div class=\"detail\">{}</div></div>",
        esc(label),
        esc(&figure.to_string()),
        esc(detail)
    )
}

/// A section of Home: its heading, what its answer says beside the rows
/// (a failure stays in its own section), its rows and its command line.
/// `always` shows the section when it has no rows.
fn section(title: &str, listed: &Listed<'_>, always: bool) -> String {
    let reply = listed.answer.value().map(|value| &value["reply"]);
    let rows = reply.and_then(|reply| reply["rows"].as_array());
    if !always
        && rows.is_some_and(Vec::is_empty)
        && matches!(
            listed.answer.outcome,
            command_surface::Outcome::Ok(_) | command_surface::Outcome::Empty(_)
        )
        && listed.answer.envelope.notes.is_empty()
        && listed
            .answer
            .envelope
            .next
            .iter()
            .all(|next| crate::protocol::query::paging::is_paging(&next.label))
        && crate::protocol::query::paging::call(
            &listed.answer.envelope.next,
            crate::protocol::query::paging::NEXT,
        )
        .is_none()
    {
        return String::new();
    }
    let mut body = format!(
        "<section class=\"home-section\"><h2>{}</h2>{}",
        esc(title),
        answer_content(&[(listed.answer, listed.command)])
    );
    if let Some(reply) = reply {
        body.push_str(&rows_or_none(reply));
        body.push_str(&search::section_links(&listed.answer.envelope.next));
    }
    write!(
        body,
        "<p class=\"meta\"><code>{}</code></p></section>",
        esc(listed.command)
    )
    .expect("writing to a String");
    body
}

/// `/`: what bare `polylogue` shows. The archive's figures from the status
/// reply, then the sessions waiting on the operator and the running ones
/// when there are any, the recent sessions, and each origin's sessions.
pub fn home(
    status: &Value,
    waiting: &Listed<'_>,
    running: &Listed<'_>,
    recent: &Listed<'_>,
) -> Page {
    let mut body = String::from("<h1 class=\"visually-hidden\">Home</h1>");
    // Times read in the zone of the logical day, which the listing names.
    let zone = recent
        .answer
        .value()
        .and_then(|value| value["reply"]["resolved"]["context"]["clock"]["day"]["zone"].as_str())
        .and_then(|name| jiff::tz::TimeZone::get(name).ok())
        .unwrap_or(jiff::tz::TimeZone::UTC);
    // The status line is the reply's headline; the view adds only when the
    // sources were last checked. The status answer's own details, above
    // the view, list everything that needs attention.
    if let Some(headline) = status_part::<Headline>(status, "headline") {
        let checked = status_part::<polylogue_model::Timestamp>(status, "last_report_at")
            .map(|at| format!(" · checked {}", polylogue_model::local_clock(at, &zone)))
            .unwrap_or_default();
        write!(
            body,
            "<p class=\"status-line\" data-headline=\"{}\">{}{}</p>",
            headline.state.as_str(),
            esc(&headline.words),
            esc(&checked)
        )
        .expect("writing to a String");
    }
    if let Some(Store { figures, .. }) = status_part::<Option<Store>>(status, "store").flatten() {
        body.push_str("<section class=\"cards\" aria-label=\"Archive\">");
        body.push_str(&card(
            "Sessions",
            figures.sessions,
            &format!(
                "{} counting subagents and resumes on their own",
                figures.sessions_physical
            ),
        ));
        if let Some(totals) = figures.totals {
            body.push_str(&card(
                "Messages",
                totals.messages,
                &format!("{} tool calls", totals.tool_calls),
            ));
        } else if let Some(last) = figures.last_summaries {
            body.push_str(&card(
                "Messages",
                "Pending",
                &format!(
                    "Last summaries · messages {} · tool calls {}",
                    last.messages, last.tool_calls
                ),
            ));
        } else {
            body.push_str(&card("Messages", "Pending", "Recomputing summaries"));
        }
        body.push_str(&card(
            "Documents",
            figures.documents,
            &status_part::<polylogue_store::read::FileCounts>(status, "files").map_or_else(
                || "stored files not counted".to_owned(),
                |files| {
                    let stored: u64 = files.counts.iter().map(|count| count.count).sum();
                    format!("{stored} stored files")
                },
            ),
        ));
        body.push_str(&match status_part::<RunningSessions>(status, "running") {
            Some(RunningSessions::Measured {
                sessions, waiting, ..
            }) => card(
                "Waiting on you · running",
                format!("{waiting} · {}", sessions.len()),
                "live sessions",
            ),
            _ => card(
                "Waiting on you · running",
                "unknown",
                "live sessions not read",
            ),
        });
        body.push_str("</section>");
    } else if let Some(error) = status_part::<String>(status, "totals_error") {
        // Why there are no figures is the headline's to say; an unreadable
        // total says its own reason.
        write!(
            body,
            "<p class=\"view-state\">Totals could not be read: {}</p>",
            esc(&error)
        )
        .expect("writing to a String");
    }
    body.push_str(&section("Waiting on you", waiting, false));
    body.push_str(&section("Running", running, false));
    body.push_str(&section("Recent sessions", recent, true));
    let origins = status_part::<Vec<OriginSessions>>(status, "origins").unwrap_or_default();
    if !origins.is_empty() {
        body.push_str("<section class=\"home-section\"><h2>Sources</h2><div class=\"table-scroll\"><table class=\"results\"><thead><tr><th>origin</th><th>sessions</th><th>latest activity</th></tr></thead><tbody>");
        for OriginSessions {
            origin,
            sessions,
            newest_active,
        } in origins
        {
            let latest = newest_active.map_or_else(
                || "unknown".to_owned(),
                |at| polylogue_model::local_minute(at, &zone),
            );
            write!(
                body,
                "<tr><td><a href=\"/search?q={}\">{}</a></td><td>{sessions}</td><td class=\"time\">{}</td></tr>",
                encode_id(&format!("origin:{origin}")),
                esc(&origin),
                esc(&latest)
            )
            .expect("writing to a String");
        }
        body.push_str("</tbody></table></div><p class=\"meta\"><a href=\"/search?q=documents\">Browse documents</a></p></section>");
    }
    layout("Home", "", "polylogue", &body).in_section(Section::Home)
}
