use super::*;
use crate::protocol::query::Navigation;
use polylogue_model::read::ReadyCall;

fn url(call: &ReadyCall) -> Option<String> {
    polylogue_render::ready::reader_url(crate::commands::declarations(), &call.request).ok()
}

fn next_link(links: &Navigation) -> Option<String> {
    let href = url(links.next.as_ref()?)?;
    Some(format!(
        "<a rel=\"next\" data-next href=\"{}\">Next</a>",
        esc(&href)
    ))
}

/// A dashboard can continue the listing exactly as it was asked. The
/// section is part of the scrubbed browser projection of the line.
pub(super) fn section_links(data: &Value) -> String {
    use serde::Deserialize;
    let Some(next) = data
        .get("navigation")
        .and_then(|value| Navigation::deserialize(value).ok())
        .and_then(|links| next_link(&links))
    else {
        return String::new();
    };
    format!("<nav class=\"paging\" aria-label=\"Result pages\">{next}</nav>")
}

fn navigation(data: &Value, links: &Navigation, continued: bool) -> String {
    let next = next_link(links);
    let mut nav = String::from("<nav class=\"paging\" aria-label=\"Result pages\">");
    if (continued || next.is_some() || links.previous.is_some())
        && let Some(rows) = data["rows"].as_array().filter(|rows| !rows.is_empty())
    {
        let offset = data["offset"].as_u64().unwrap_or_default();
        let _ = write!(
            nav,
            "<span class=\"range\">Rows {}–{}</span>",
            offset + 1,
            offset + rows.len() as u64
        );
    }
    if let Some(first) = url(&links.first) {
        let label = if continued { "First" } else { "Rerun" };
        let _ = write!(nav, "<a href=\"{}\">{label}</a>", esc(&first));
    }
    if let Some(previous) = links.previous.as_ref().and_then(url) {
        let _ = write!(
            nav,
            "<a rel=\"prev\" href=\"{}\">Previous</a>",
            esc(&previous)
        );
    }
    if let Some(next) = next {
        nav.push_str(&next);
    }
    nav.push_str("</nav>");
    nav
}

/// A row page has a table or a list of hits. A measure has its own report.
pub fn search(
    query: &str,
    data: &Value,
    links: Option<&Navigation>,
    continued: bool,
    report: &str,
    command: &str,
) -> Page {
    let mut body = String::new();
    if let Some(rows) = results(data, true) {
        let _ = write!(
            body,
            "<h1 class=\"summary\">{} <span class=\"for\">for</span> <code>{}</code></h1>",
            esc(&polylogue_render::results::summary(data)),
            esc(query)
        );
        if data["ranked"] == true {
            body.push_str("<p class=\"meta\">Ordered by relevance.</p>");
        }
        body.push_str(&rows);
    } else {
        let _ = write!(
            body,
            "<h1 class=\"summary\"><code>{}</code></h1><pre class=\"report\">{}</pre>",
            esc(query),
            esc(report)
        );
    }
    if let Some(links) = links {
        if let Some(why) = url(&links.why) {
            let label = if links.why.request.arguments["why"] != true {
                "Hide explanation"
            } else if continued {
                "Explain from the first page"
            } else {
                "Explain these rows"
            };
            let _ = write!(
                body,
                "<p class=\"meta\"><a href=\"{}\">{label}</a></p>",
                esc(&why)
            );
        }
        body.push_str(&navigation(data, links, continued));
    }
    let mut page = layout(query, query, command, &body).in_section(Section::Search);
    page.handle = data["resolved"]["query"].as_str().map(str::to_owned);
    page
}
