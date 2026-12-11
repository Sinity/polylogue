use super::*;

/// The options every page of one listing is asked with, which its cursors
/// are bound to, and the cursor this page was read from. Where the page
/// sits among the others is the reply's: its `offset`, and its `previous`
/// and `next` cursors.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Paging {
    pub why: bool,
    pub page_size: Option<u64>,
    /// The columns the listing was asked with, when it named them.
    pub fields: Vec<String>,
    /// The cursor this page was read from; `None` on the first page.
    pub cursor: Option<String>,
}

impl Paging {
    /// The first page of a view's section, listed with this page size and
    /// read on in the search page.
    pub(super) fn section(page_size: Option<u64>) -> Self {
        Self {
            page_size,
            ..Self::default()
        }
    }

    /// The results page of `query` read from this paging's cursor.
    pub(super) fn url(&self, query: &str) -> String {
        let mut url = format!("/search?q={}", encode_id(query));
        if self.why {
            url.push_str("&why=true");
        }
        if let Some(size) = self.page_size {
            let _ = write!(url, "&page_size={size}");
        }
        for field in &self.fields {
            let _ = write!(url, "&fields={}", encode_id(field));
        }
        if let Some(cursor) = &self.cursor {
            let _ = write!(url, "&cursor={}", encode_id(cursor));
        }
        url
    }

    /// The same listing read from `cursor`, or from its start.
    fn at(&self, cursor: Option<&str>) -> Self {
        Self {
            cursor: cursor.map(str::to_owned),
            ..self.clone()
        }
    }

    /// The page after the one `data` is, when the reply names one.
    pub(super) fn next(&self, query: &str, data: &Value) -> Option<String> {
        Some(self.at(Some(data["next"].as_str()?)).url(query))
    }

    /// Which rows this page shows, and the links to the pages around it,
    /// from the reply's own `offset`, `previous` and `next`.
    fn navigation(&self, query: &str, data: &Value) -> String {
        let shown = data["rows"].as_array().map_or(0, Vec::len) as u64;
        let next = self.next(query, data);
        if self.cursor.is_none() && next.is_none() {
            return String::new();
        }
        let mut nav = String::from("<nav class=\"paging\" aria-label=\"Result pages\">");
        if let Some(offset) = data["offset"].as_u64().filter(|_| shown > 0) {
            let _ = write!(
                nav,
                "<span class=\"range\">Rows {}–{}</span>",
                offset + 1,
                offset + shown
            );
        }
        if self.cursor.is_some() {
            let _ = write!(
                nav,
                "<a href=\"{}\">First</a>",
                esc(&self.at(None).url(query))
            );
        }
        if let Some(previous) = data["previous"].as_str() {
            let _ = write!(
                nav,
                "<a rel=\"prev\" href=\"{}\">Previous</a>",
                esc(&self.at(Some(previous)).url(query))
            );
        }
        if let Some(next) = next {
            let _ = write!(
                nav,
                "<a rel=\"next\" data-next href=\"{}\">Next</a>",
                esc(&next)
            );
        }
        nav.push_str("</nav>");
        nav
    }
}

/// A listing as the search view: what it shows of what matched, for which
/// query, then the rows and the pages around them. `report` is the reply as
/// the command line prints it, shown when the reply is not rows: a
/// measure's report reads here as it does there. `command` is the command
/// line of the request.
pub fn search(query: &str, data: &Value, paging: &Paging, report: &str, command: &str) -> Page {
    let mut body = String::new();
    match results(data, true) {
        Some(rows) => {
            let _ = write!(
                body,
                "<h1 class=\"summary\">{} <span class=\"for\">for</span> <code>{}</code></h1><p class=\"meta\">",
                esc(&polylogue_render::results::summary(data)),
                esc(query)
            );
            if data["ranked"] == true {
                body.push_str("Ordered by relevance. ");
            }
            if !paging.why {
                // Listing cursors are issued for one value of `why`.
                let label = if paging.cursor.is_some() {
                    "Explain from the first page"
                } else {
                    "Explain these rows"
                };
                let mut explained = paging.at(None);
                explained.why = true;
                let _ = write!(
                    body,
                    "<a href=\"{}\">{label}</a>",
                    esc(&explained.url(query))
                );
            }
            body.push_str("</p>");
            body.push_str(&rows);
        }
        None => {
            let _ = write!(
                body,
                "<h1 class=\"summary\"><code>{}</code></h1><pre class=\"report\">{}</pre>",
                esc(query),
                esc(report)
            );
        }
    }
    body.push_str(&paging.navigation(query, data));
    let mut page = layout(query, query, command, &body).in_section(Section::Search);
    page.handle = data["resolved"]["query"].as_str().map(str::to_owned);
    page
}
