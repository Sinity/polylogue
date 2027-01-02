use super::*;
use crate::protocol::query::paging;
use command_surface::{Next, RunnableRequest};

fn url(request: &RunnableRequest) -> Option<String> {
    polylogue_render::ready::reader_url(crate::commands::declarations(), request).ok()
}

fn next_link(next: &[Next]) -> Option<String> {
    let href = url(paging::call(next, paging::NEXT)?)?;
    Some(format!(
        "<a rel=\"next\" data-next href=\"{}\">Next</a>",
        esc(&href)
    ))
}

/// A dashboard can continue the listing exactly as it was asked, by the
/// answer's next page call.
pub(super) fn section_links(next: &[Next]) -> String {
    let Some(next) = next_link(next) else {
        return String::new();
    };
    format!("<nav class=\"paging\" aria-label=\"Result pages\">{next}</nav>")
}

fn navigation(data: &Value, links: &[Next]) -> String {
    let next = next_link(links);
    let previous = paging::call(links, paging::PREVIOUS).and_then(url);
    let first = paging::call(links, paging::FIRST).and_then(url);
    let mut nav = String::from("<nav class=\"paging\" aria-label=\"Result pages\">");
    if (first.is_some() || next.is_some() || previous.is_some())
        && let Some(rows) = data["rows"].as_array().filter(|rows| !rows.is_empty())
    {
        let offset = data["offset"].as_u64().unwrap_or_default();
        write!(
            nav,
            "<span class=\"range\">Rows {}–{}</span>",
            offset + 1,
            offset + rows.len() as u64
        )
        .expect("writing to a String");
    }
    if let Some(first) = first {
        write!(nav, "<a href=\"{}\">First</a>", esc(&first)).expect("writing to a String");
    }
    if let Some(previous) = previous {
        write!(
            nav,
            "<a rel=\"prev\" href=\"{}\">Previous</a>",
            esc(&previous)
        )
        .expect("writing to a String");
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
    extra: Option<&crate::protocol::line::Discovery>,
    links: &[Next],
    notes: &[String],
    report: &str,
    command: &str,
) -> Page {
    let mut body = String::new();
    if let Some(found) = extra {
        write!(body, "<h1>Matches for <code>{}</code></h1>", esc(query)).unwrap();
        body.push_str(&crate::print::discovery(
            found,
            crate::print::DiscoveryView::Web(notes),
        ));
    } else if let Some(rows) = results(data, true, notes) {
        write!(
            body,
            "<h1 class=\"summary\">{} <span class=\"for\">for</span> <code>{}</code></h1>",
            esc(&polylogue_render::results::summary(data)),
            esc(query)
        )
        .expect("writing to a String");
        if data["ranked"] == true {
            body.push_str("<p class=\"meta\">Ordered by relevance.</p>");
        }
        body.push_str(&rows);
    } else {
        write!(
            body,
            "<h1 class=\"summary\"><code>{}</code></h1><pre class=\"report\">{}</pre>",
            esc(query),
            esc(report)
        )
        .expect("writing to a String");
    }
    for (label, shown) in [
        (paging::EXPLAIN, "Explain these rows"),
        (paging::EXPLAIN_FROM_FIRST, "Explain from the first page"),
        (paging::UNEXPLAIN, "Hide explanation"),
    ] {
        if let Some(why) = paging::call(links, label).and_then(url) {
            write!(
                body,
                "<p class=\"meta\"><a href=\"{}\">{shown}</a></p>",
                esc(&why)
            )
            .expect("writing to a String");
        }
    }
    let data = if extra.is_some() {
        &data["content"]
    } else {
        data
    };
    body.push_str(&navigation(data, links));
    let mut page = layout(query, query, command, &body).in_section(Section::Search);
    page.handle = data["resolved"]["query"].as_str().map(str::to_owned);
    page
}
