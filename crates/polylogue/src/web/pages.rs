//! The views that are not readings, each as a `Page` for the shared frame
//! (`polylogue_render::web::Page`), which the reader's pages use too.

use polylogue_render::html::escape as esc;
use polylogue_render::{results, shell_quote};
use web_shell::encode_url_component as encode_id;
mod cost;
mod day;
mod overview;
mod search;
pub use cost::{cost, cost_form, cost_query};
pub use day::{day, day_queries};
pub use overview::{RECENT_SESSIONS, home};
pub use search::{Paging, search};
use serde_json::Value;
use std::fmt::Write as _;

pub use polylogue_render::web::{Page, Section};

/// A view whose content is already escaped markup, for the shared frame.
pub fn layout(title: &str, query: &str, cli: &str, body: &str) -> Page {
    Page::new(title, query, cli, maud::PreEscaped(body.to_owned()))
}

/// The frame's status strip: the words of `status --line`, which a status
/// bar on the command line shows, or why the status could not be read.
pub fn status_strip(status: &command_surface::Answer<Value>, now_ms: i64) -> maud::Markup {
    use serde::Deserialize as _;
    let read = status
        .value()
        .map(crate::protocol::status::Answer::deserialize);
    maud::html! { @match read {
        Some(Ok(reply)) => {
            span class="daemon-state" { (crate::cli::status_view::line(&reply, &crate::cli::problems(status), now_ms)) }
        },
        _ => {
            span class="daemon-state" data-state="unavailable" {
                "status unavailable"
                @if let command_surface::Outcome::Error(failure) = &status.outcome { ": " (&failure.message) }
            }
        },
    } }
}

/// The command line a view's query runs as, shown as the page's "copy as
/// CLI" line and in its failure details.
pub(crate) fn query_command(query: &str, why: bool, cursor: Option<&str>) -> String {
    let mut command = String::from("polylogue");
    if why {
        command.push_str(" --why");
    }
    if let Some(cursor) = cursor {
        command.push_str(&format!(" --cursor {}", shell_quote(cursor)));
    }
    command.push_str(&format!(" -- {}", shell_quote(query)));
    command
}

/// A reply's rows as a table, or `None` for a reply that is not rows (a
/// measure's report). Navigation follows compiler-owned column reference
/// metadata.
fn results_table(data: &Value) -> Option<String> {
    if !data["rows"].is_array() || !data["columns"].is_array() {
        return None;
    }
    let mut table_data = data.clone();
    if let Some(table) = table_data.as_object_mut() {
        table.remove("next");
    }
    let mut table = Vec::new();
    let _ = results::linked_html(&table_data, &mut table, &|column, value| {
        let id = value.as_str()?;
        let route = match column["reference"].as_str()? {
            "session" => "s",
            "document" => "d",
            "message" => "m",
            "annotation" => "a",
            // A hit opens at its message, with the messages around it.
            "hit" => return Some(format!("/m/{}?around=3", encode_id(id))),
            _ => return None,
        };
        Some(format!("/{route}/{}", encode_id(id)))
    });
    Some(String::from_utf8_lossy(&table).into_owned())
}
/// A section's rows, or that its query gave none to show.
fn rows_or_none(data: &Value) -> String {
    results_table(data).unwrap_or_else(|| "<p>No rows.</p>".into())
}

/// The continuation of a section's rows, read on in the search page with
/// the page size the section was listed with.
fn next_results(query: &str, page_size: Option<u64>, data: &Value) -> String {
    let shown = data["rows"].as_array().map_or(0, Vec::len) as u64;
    Paging::section(page_size)
        .next(query, data, shown)
        .map(|href| {
            format!(
                "<nav class=\"paging\" aria-label=\"Result pages\"><a rel=\"next\" data-next href=\"{}\">Next</a></nav>",
                esc(&href)
            )
        })
        .unwrap_or_default()
}
/// A page for an error: a typed kind and a message, never a local path or
/// a stack trace.
pub fn error_page(kind: &str, message: &str) -> Page {
    layout(
        kind,
        "",
        "polylogue status",
        &format!(
            "<div class=\"error\" role=\"alert\"><h1>{}</h1><p>{}</p></div>",
            esc(kind),
            esc(message)
        ),
    )
}

/// `/auth`: takes the token from the URL fragment (never sent to the
/// server or kept in history) and exchanges it for the archive's cookie.
pub fn auth() -> Page {
    layout(
        "Sign in",
        "",
        "polylogue web",
        "<div class=\"auth\" id=\"auth\"><p>Sign-in is needed. The daemon may have restarted. Run <code>polylogue web</code> again to sign in and return to your page.</p></div><script type=\"module\" src=\"/assets/auth.js\"></script>",
    )
}

/// The operation's completeness, failure and next calls, shared by every view.
pub(super) fn answer_content<T>(answers: &[(&command_surface::Answer<T>, &str)]) -> String {
    use command_surface::Outcome;
    let table = crate::commands::declarations();
    maud::html! {
        section class="answer-details" aria-label="Answer details" {
            @for (answer, cli) in answers {
                @match &answer.outcome {
                    Outcome::Degraded { missing, .. } => {
                        div class="view-state" role="status" {
                            p { "Partial results" }
                            ul { @for reason in missing { li { (reason) } } }
                        }
                    },
                    Outcome::Error(failure) => {
                        div class="error" role="alert" {
                            h1 { "Read failed" }
                            @if let Some(code) = &failure.code { p { code { (code) } } }
                            p { (&failure.message) }
                            @if let Some(hint) = &failure.hint { p { (hint) } }
                            @match failure.suggestion() {
                                Some(command_surface::Suggestion::Query(query)) => {
                                    p { "Try " a href=(format!("/search?q={}", encode_id(query))) { code { (query) } } }
                                },
                                Some(command_surface::Suggestion::Request(request)) => { p { "Try " (follow(table, request, "this request")) } },
                                None => {},
                            }
                            @if !cli.is_empty() { p { "Command: " code { (cli) } } }
                        }
                    },
                    _ => {},
                }
                @for note in &answer.envelope.notes { p class="note" { (note) } }
                @for next in &answer.envelope.next { p { (follow(table, &next.request, &next.label)) } }
            }
        }
    }
    .into_string()
}

/// A request the answer offers, as something to do in the browser: a link
/// to its page when a GET runs it, with its command beside it; a request
/// that writes is its command alone.
fn follow(
    table: &command_surface::OperationDeclarations,
    request: &command_surface::RunnableRequest,
    label: &str,
) -> maud::Markup {
    let cli = crate::protocol::person_line(request);
    maud::html! {
        @match polylogue_render::ready::reader_url(table, request) {
            Ok(url) => { a class="follow" href=(url) { (label) } " " code { (cli) } },
            Err(_) => { (label) ": " code { (cli) } },
        }
    }
}
#[cfg(test)]
mod tests;
