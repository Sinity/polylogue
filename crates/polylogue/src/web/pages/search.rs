use super::*;

/// Where a page of results sits among the pages read before it. Cursors
/// are opaque and go forward only, so the way back travels in the URL:
/// each earlier page's row offset and cursor (`back`), oldest first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Paging {
    /// The listing's own options, which a cursor is bound to: every page of
    /// one listing asks with the same ones.
    pub why: bool,
    pub page_size: Option<u64>,
    /// The columns the listing was asked with, when it named them.
    pub fields: Vec<String>,
    /// The cursor this page was read from; `None` on the first page.
    pub cursor: Option<String>,
    /// The pages between the first and this one, each `OFFSET.CURSOR`.
    pub back: Vec<String>,
    /// The earliest of those pages were left out of `back` to bound the URL.
    pub cut: bool,
    /// The rows on the pages before this one.
    pub before: u64,
}

impl Default for Paging {
    /// The first page of a listing, asked as every client asks it.
    fn default() -> Self {
        Self {
            why: false,
            page_size: None,
            fields: Vec::new(),
            cursor: None,
            back: Vec::new(),
            cut: false,
            before: 0,
        }
    }
}

/// The longest trail of earlier pages a URL carries.
const BACK_BYTES: usize = 12_000;

impl Paging {
    /// The paging a results URL asks for, from its query pairs.
    pub fn from_pairs(pairs: &[(String, String)]) -> Self {
        let one = |name: &str| {
            pairs
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value.as_str())
        };
        Self {
            why: one("why") == Some("true"),
            page_size: one("page_size").and_then(|value| value.parse().ok()),
            fields: pairs
                .iter()
                .filter(|(key, _)| key == "fields")
                .map(|(_, value)| value.clone())
                .collect(),
            cursor: one("cursor").map(str::to_owned),
            back: pairs
                .iter()
                .filter(|(key, _)| key == "back")
                .map(|(_, value)| value.clone())
                .collect(),
            cut: one("cut").is_some(),
            before: one("before")
                .and_then(|value| value.parse().ok())
                .unwrap_or(0),
        }
    }

    /// Whether a query value of the results URL is this trail's, not the
    /// request's.
    pub fn owns(name: &str) -> bool {
        matches!(name, "back" | "cut" | "before")
    }

    /// The first page of a view's section, listed with these options and
    /// read on in the search page.
    pub(super) fn section(page_size: Option<u64>) -> Self {
        Self {
            why: false,
            page_size,
            ..Self::default()
        }
    }

    fn url(&self, query: &str) -> String {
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
        for page in &self.back {
            let _ = write!(url, "&back={}", encode_id(page));
        }
        if self.cut {
            url.push_str("&cut=1");
        }
        if self.before > 0 {
            let _ = write!(url, "&before={}", self.before);
        }
        url
    }

    /// The page after this one, which showed `shown` rows.
    pub(super) fn next(&self, query: &str, data: &Value, shown: u64) -> Option<String> {
        let mut next = Self {
            cursor: Some(data["next"].as_str()?.to_owned()),
            before: self.before + shown,
            ..self.clone()
        };
        if let Some(cursor) = &self.cursor {
            next.back.push(format!("{}.{cursor}", self.before));
        }
        while next.back.iter().map(String::len).sum::<usize>() > BACK_BYTES {
            next.back.remove(0);
            next.cut = true;
        }
        Some(next.url(query))
    }

    /// The page before this one: the last page of the trail, or the first
    /// page when the trail is whole and empty. `None` on the first page and
    /// where the trail was cut short.
    fn previous(&self, query: &str) -> Option<String> {
        self.cursor.as_ref()?;
        let mut back = self.back.clone();
        let previous = match back.pop() {
            Some(page) => {
                let (before, cursor) = page.split_once('.')?;
                Self {
                    cursor: Some(cursor.to_owned()),
                    back,
                    before: before.parse().ok()?,
                    ..self.clone()
                }
            }
            None if self.cut => return None,
            None => self.first(),
        };
        Some(previous.url(query))
    }

    /// The first page of this listing.
    fn first(&self) -> Self {
        Self {
            why: self.why,
            page_size: self.page_size,
            fields: self.fields.clone(),
            ..Self::default()
        }
    }

    /// Which rows this page shows, and the links to the pages around it.
    fn navigation(&self, query: &str, data: &Value) -> String {
        let shown = data["rows"].as_array().map_or(0, Vec::len) as u64;
        let next = self.next(query, data, shown);
        if self.cursor.is_none() && next.is_none() {
            return String::new();
        }
        let mut nav = String::from("<nav class=\"paging\" aria-label=\"Result pages\">");
        // A continued page that came without its offset cannot say which
        // rows it shows.
        if shown > 0 && (self.cursor.is_none() || self.before > 0) {
            let _ = write!(
                nav,
                "<span class=\"range\">Rows {}–{}</span>",
                self.before + 1,
                self.before + shown
            );
        }
        if self.cursor.is_some() {
            let _ = write!(
                nav,
                "<a href=\"{}\">First</a>",
                esc(&self.first().url(query))
            );
        }
        if let Some(previous) = self.previous(query) {
            let _ = write!(
                nav,
                "<a rel=\"prev\" href=\"{}\">Previous</a>",
                esc(&previous)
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
            // The reasons for these rows are the same request with `why`.
            if !paging.why {
                let explained = Paging {
                    why: true,
                    ..paging.clone()
                };
                let _ = write!(
                    body,
                    "<a href=\"{}\">Explain these rows</a>",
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
