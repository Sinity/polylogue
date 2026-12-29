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
pub fn section(title: &str, listed: &Listed<'_>, always: bool) -> String {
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
    part(title, listed, |data| {
        rows_or_none(data, &listed.answer.envelope.notes)
    })
}

/// Home's status, figures and sources use the configured logical day zone.
pub fn overview(listed: &Listed<'_>, zone: &jiff::tz::TimeZone) -> String {
    let mut body = answer_content(&[(listed.answer, listed.command)]);
    let Some(status) = listed.answer.value() else {
        return body;
    };
    if let Some(headline) = status_part::<Headline>(status, "headline") {
        let checked = status_part::<polylogue_model::Timestamp>(status, "last_report_at")
            .map(|at| format!(" · checked {}", polylogue_model::local_clock(at, zone)))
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
    let observed = |ms: &Value| {
        ms.as_i64()
            .and_then(polylogue_model::Timestamp::from_unix_ms)
            .map_or_else(
                || "unknown".to_owned(),
                |at| polylogue_model::local_minute(at, zone),
            )
    };
    let origins = status_part::<Vec<OriginSessions>>(status, "origins").unwrap_or_default();
    let extensions = status["extensions"].as_object();
    body.push_str(&maud::html! {
        @if !origins.is_empty() {
            section class="home-section" {
                h2 { "Sources" }
                div class="table-scroll" {
                    table class="results" {
                        thead { tr { th { "origin" } th { "sessions" } th { "latest activity" } th { "last capture" } th { "state" } } }
                        tbody {
                            @for source in origins {
                                @let name = &source.origin;
                                tr {
                                    td { a href=(format!("/search?q={}",encode_id(&format!("origin:{name}")))) { (name) } }
                                    td { (source.sessions) }
                                    td class="time" { (source.newest_active.map_or_else(|| "unknown".to_owned(),|at| polylogue_model::local_minute(at,zone))) }
                                    td class="time" { (source.newest.map_or_else(|| "unknown".to_owned(),|at| polylogue_model::local_minute(at,zone))) }
                                    td { (source.state) @if let Some(reason) = source.reason { " (" (reason) ")" } }
                                }
                            }
                        }
                    }
                }
                p class="meta" { a href="/search?q=documents" { "Browse documents" } }
            }
        }
        section class="home-section" {
            h2 { "Browser extensions" }
            @if let Some(contacts) = extensions.filter(|items| !items.is_empty()) {
                div class="table-scroll" {
                    table class="results" {
                        thead { tr { th { "profile" } th { "last contact since startup" } th { "revision" } th { "installed / captured" } th { "problems" } } }
                        tbody { @for (profile,contact) in contacts {
                            tr {
                                td { (profile) }
                                td class="time" { (observed(&contact["at_ms"])) }
                                td { (contact["revision"].as_str().unwrap_or("unknown")) }
                                td {
                                    (contact["installed_version"].as_str().unwrap_or("unknown")) " / "
                                    (contact["capture_version"].as_str().unwrap_or("unknown"))
                                    @if contact["version_mismatch"] == true { " (mismatch)" }
                                }
                                td {
                                    @if let Some(items) = contact["problems"].as_array() {
                                        (items.len())
                                        @for item in items { div { (item["text"].as_str().unwrap_or("unknown")) } }
                                    } @else { "unknown" }
                                }
                            }
                        } }
                    }
                }
            } @else { p { "Contact unknown. No extension has reported since startup." } }
        }
    }.into_string());
    body
}
