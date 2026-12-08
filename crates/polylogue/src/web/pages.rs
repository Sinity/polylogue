//! Product pages share the common frame, assets and keyboard behavior.
//! Read pages consume typed ReadDocument markup from the same renderer.

use polylogue_render::html::{encode_path_segment as encode_id, escape as esc};
use polylogue_render::{results, shell_quote};
mod cost;
mod day;
mod overview;
mod search;
pub use cost::{DEFAULT_SCOPE, EXPENSIVE, cost, cost_queries};
pub use day::{day, day_queries};
pub use overview::{HOME_NOTES, HOME_SESSIONS, home};
pub use search::{Paging, search};
use serde_json::Value;
use std::fmt::Write as _;

/// Every product page uses the common frame and browser behavior.
pub(crate) fn frame<'a>(title: &'a str, query: &'a str, cli: &'a str) -> web_shell::Frame<'a> {
    let mut frame = web_shell::Frame::new(web_shell::Product::Polylogue, title, "/search", cli);
    frame.query = query;
    frame.navigation = polylogue_render::web::navigation_entries();
    frame
}
pub fn layout(title: &str, query: &str, cli: &str, body: &str) -> String {
    // Existing product templates produce escaped markup. Read pages below
    // consume typed ReadDocument markup directly without this string adapter.
    let body = maud::PreEscaped(body.to_owned());
    polylogue_render::terminal::escape(
        &frame(title, query, cli)
            .render(&body, &|body: &web_shell::Markup| body.clone())
            .into_string(),
    )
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
/// the page size and fields the section was listed with.
fn next_results(query: &str, page_size: Option<u64>, fields: &[&str], data: &Value) -> String {
    let shown = data["rows"].as_array().map_or(0, Vec::len) as u64;
    Paging::section(page_size, fields)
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
pub fn error_page(kind: &str, message: &str) -> String {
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
pub fn auth() -> String {
    layout(
        "Sign in",
        "",
        "polylogue web",
        "<div class=\"auth\" id=\"auth\"><p>Sign-in is needed. The daemon may have restarted. Run <code>polylogue web</code> again to sign in and return to your page.</p></div><script type=\"module\" src=\"/assets/auth.js\"></script>",
    )
}

/// The operation's completeness, failure and next calls, shared by every view.
pub(super) fn answer_content<T>(answers: &[(&command_surface::Answer<T>, &str)]) -> String {
    maud::html! {
        section class="answer-details" aria-label="Answer details" {
            @for (answer, cli) in answers { (answer_details(answer, cli, false)) }
        }
    }
    .into_string()
}
/// One answer's completeness, failure, notes and next calls. In a panel the
/// failure is the section's own, under the section's heading.
fn answer_details<T>(answer: &command_surface::Answer<T>, cli: &str, panel: bool) -> maud::Markup {
    use command_surface::Outcome;
    let table = crate::commands::declarations();
    maud::html! {
                @match &answer.outcome {
                    Outcome::Degraded { missing, .. } => {
                        div class="view-state" role="status" {
                            p { "Partial results" }
                            ul { @for reason in missing { li { (reason) } } }
                        }
                    },
                    Outcome::Error(failure) => {
                        div class="error" role="alert" {
                            @if panel { p { strong { "This section could not be read" } } } @else { h1 { "Read failed" } }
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
/// A listing a view's section asks for: its query, page size and fields.
pub struct Listing {
    pub query: String,
    pub page_size: u64,
    pub fields: &'static [&'static str],
}
impl Listing {
    /// The command line that lists the same rows.
    pub fn command(&self) -> String {
        format!(
            "polylogue --page-size {} --fields {} -- {}",
            self.page_size,
            self.fields.join(","),
            shell_quote(&self.query)
        )
    }
    /// The section's table and the link that reads on from it.
    fn rows(&self, data: &Value) -> String {
        format!(
            "{}{}<p class=\"meta\"><code>{}</code></p>",
            rows_or_none(data),
            next_results(&self.query, Some(self.page_size), self.fields, data),
            esc(&self.command())
        )
    }
}
/// A figure a view leads with: its name, the figure and a line under it.
fn card(name: &str, figure: &str, under: &str) -> String {
    format!(
        "<div class=\"card\"><div class=\"card-name\">{}</div><div class=\"card-figure\">{}</div><div class=\"card-under\">{}</div></div>",
        esc(name),
        esc(figure),
        under
    )
}
/// One section of a view, asked with its own line. It shows what its line
/// answered, or says why it could not, and the sections beside it are shown
/// either way.
pub struct Panel<'a> {
    /// The answer's completeness, failure, notes and next calls.
    details: String,
    /// What the line answered; `None` when it failed.
    value: Option<&'a Value>,
}
impl<'a> Panel<'a> {
    /// The panel of `answer` to the line `cli`, showing `part` of its value.
    pub fn of(
        answer: &'a command_surface::Answer<Value>,
        cli: &str,
        part: impl FnOnce(&'a Value) -> &'a Value,
    ) -> Self {
        let details = answer_details(answer, cli, true).into_string();
        Self {
            details: if details.is_empty() {
                details
            } else {
                format!(
                    "<section class=\"answer-details\" aria-label=\"Answer details\">{details}</section>"
                )
            },
            value: answer.value().map(part),
        }
    }
    /// A panel that answered `value`.
    #[cfg(test)]
    pub fn answered(value: &'a Value) -> Self {
        Self {
            details: String::new(),
            value: Some(value),
        }
    }
    /// The section: its heading, the answer's details, then its content.
    fn section(&self, heading: &str, content: impl FnOnce(&Value) -> String) -> String {
        format!(
            "<section class=\"panel\" id=\"{}\"><h2>{}</h2>{}{}</section>",
            esc(&heading.to_lowercase().replace([' ', ','], "-")),
            esc(heading),
            self.details,
            self.value.map(content).unwrap_or_default()
        )
    }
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
