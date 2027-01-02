//! The views that are not readings, each as a `Page` for the shared frame
//! (`polylogue_render::web::Page`), which the reader's pages use too.

use polylogue_render::html::escape as esc;
use web_shell::encode_url_component as encode_id;
mod cost;
mod day;
mod overview;
mod search;
mod waiting;
pub use cost::{
    DEFAULT_SCOPE, EXPENSIVE_FIELDS, MOST_EXPENSIVE, cost_form, cost_part, cost_queries,
};
pub use day::{day_form, day_part, day_queries};
pub use overview::{Listed, RECENT, RECENT_SESSIONS, RUNNING, WAITING, overview, section};
pub use search::search;
use serde_json::Value;
use std::fmt::Write as _;
pub use waiting::{held, permissions};

pub use polylogue_render::web::{Page, Section};

/// A view whose content is already escaped markup, for the shared frame.
pub fn layout(title: &str, query: &str, cli: &str, body: &str) -> Page {
    Page::new(title, query, cli, maud::PreEscaped(body.to_owned()))
}

/// The frame's status strip: the status reply's one-line form, the text
/// `status --line` prints, marked with the headline's state; or why the
/// status could not be read.
pub fn status_strip(status: &command_surface::Answer<Value>) -> maud::Markup {
    let headline = status.value().and_then(|reply| {
        overview::status_part::<crate::protocol::status::Headline>(reply, "headline")
    });
    maud::html! { @match headline {
        Some(headline) => {
            span class="daemon-state" data-headline=(headline.state.as_str()) { (headline.line) }
        },
        None => {
            span class="daemon-state" data-state="unavailable" {
                "status unavailable"
                @if let command_surface::Outcome::Error(failure) = &status.outcome { ": " (&failure.message) }
            }
        },
    } }
}

/// A reply's rows as the shared renderer draws them, or `None` for a reply
/// that is not rows (a measure's report). `counted` leaves out the count
/// line, for a view whose heading gives it.
fn results(data: &Value, counted: bool, notes: &[String]) -> Option<String> {
    if !data["rows"].is_array() || !data["columns"].is_array() {
        return None;
    }
    let mut html = Vec::new();
    polylogue_render::results::linked_html(data, &mut html, counted, notes)
        .expect("writing to a byte vector");
    Some(String::from_utf8_lossy(&html).into_owned())
}
/// A section's rows, or that its query gave none to show.
fn rows_or_none(data: &Value, notes: &[String]) -> String {
    results(data, false, notes).unwrap_or_else(|| "<p>No rows.</p>".into())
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
        "<details class=\"meta\"><summary>Command</summary><p class=\"meta\"><code>{}</code></p></details></section>",
        esc(listed.command)
    )
    .expect("writing to a String");
    body
}

/// A page for an error: a typed kind and a message, never a local path or
/// a stack trace.
pub fn error_page(kind: &str, message: &str) -> Page {
    layout(
        kind,
        "",
        "polylogue --corpus CHOOSE status",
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
        "polylogue --corpus CHOOSE web",
        "<div class=\"auth\" id=\"auth\"><p>Sign-in is needed. The daemon may have restarted. Run <code>polylogue --corpus CHOOSE web</code> again to sign in and return to your page.</p></div><script type=\"module\" src=\"/assets/auth.js\"></script>",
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
                    Outcome::Error(failure) | Outcome::ErrorAfter { error: failure, .. } => {
                        div class="error" role="alert" {
                            h1 { "Read failed" }
                            @if let Some(code) = &failure.code { p { code { (code) } } }
                            p { (&failure.message) }
                            @if let Some(hint) = &failure.hint { p { (hint) } }
                            @if !failure.candidates().is_empty() {
                                ul { @for candidate in failure.candidates() { li { pre { (candidate) } } } }
                            }
                            @match crate::print::separate_suggestion(failure, &answer.envelope.next) {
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
                // A listing's view draws its paging calls as navigation.
                @for next in answer.envelope.next.iter().filter(|next| !crate::protocol::query::paging::is_paging(&next.label)) {
                    p { (follow(table, &next.request, &next.label)) }
                }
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
    let cli = super::browser_command(request);
    maud::html! {
        @match polylogue_render::ready::reader_url(table, request) {
            Ok(url) => { a class="follow" href=(url) { (label) } " " code { (cli) } },
            Err(_) => { (label) ": " code { (cli) } },
        }
    }
}
#[cfg(test)]
mod tests;
