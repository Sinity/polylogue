//! The typed read page in the shared frame. Selection and ready calls are
//! already resolved by the operation; this module formats no cursors.
use crate::ready::reader_url;
use command_surface::{Failure, OperationDeclarations, RunnableRequest};
use maud::{Markup, html};
use polylogue_model::JsonExt;
use polylogue_model::{
    missing::Missing,
    read::{ReadPage, ReadyCall, View},
};

/// The navigation's sections, for the one a view belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Section {
    Home,
    Search,
    Cost,
}

/// One view's content for the shared frame: every route renders through
/// this, so the header, the footer command and the status strip are drawn
/// one way.
pub struct Page {
    pub title: String,
    /// The query field's text.
    pub query: String,
    /// The command line that reproduces the view.
    pub command: String,
    /// The MCP tool call that reproduces the view.
    pub tool_call: Option<String>,
    /// The query the view's rows come from (`query:<hash>`), shown beside
    /// the footer line.
    pub handle: Option<String>,
    pub section: Option<Section>,
    pub body: Markup,
    pub left: Option<Markup>,
    pub inspector: Option<Markup>,
}

impl Page {
    pub fn new(title: &str, query: &str, command: &str, body: Markup) -> Self {
        Self {
            title: title.to_owned(),
            query: query.to_owned(),
            command: command.to_owned(),
            tool_call: None,
            handle: None,
            section: None,
            body,
            left: None,
            inspector: None,
        }
    }

    pub fn with_tool_call(mut self, tool_call: Option<String>) -> Self {
        self.tool_call = tool_call;
        self
    }

    pub fn in_section(mut self, section: Section) -> Self {
        self.section = Some(section);
        self
    }

    /// The page as a document, with `status` in the frame's status strip.
    pub fn render(&self, status: &Markup) -> String {
        let mut frame = web_shell::Frame::new(
            web_shell::Product::Polylogue,
            &self.title,
            "/search",
            &self.command,
        );
        frame.query = &self.query;
        frame.tool_call = self.tool_call.as_deref().map(Into::into);
        frame.result_handle = self.handle.as_deref();
        let navigation = navigation(self.section);
        frame.navigation = &navigation;
        frame.status = status.clone();
        frame.left = self.left.clone();
        frame.inspector = self.inspector.clone();
        crate::terminal::escape(
            &frame
                .render(&self.body, &|body: &Markup| body.clone())
                .into_string(),
        )
    }
}

pub fn read(
    page: &ReadPage,
    table: &OperationDeclarations,
    request: &RunnableRequest,
    view_url: impl Fn(View) -> Result<String, Failure>,
) -> Result<Page, Failure> {
    let title = page
        .document
        .header
        .title
        .value()
        .map_or(page.document.header.target.as_str(), String::as_str);
    let selection = request
        .arguments
        .str("selection")
        .unwrap_or(&page.document.header.target);
    // A reading of a query's rows is named by the question, which its
    // header carries however the page was asked for.
    let target = &page.document.header.target;
    let query = match &page.document.header.kind {
        polylogue_model::read::HeaderKind::Query { query } => Some(query.as_str()),
        _ => None,
    };
    let title = query.unwrap_or(title);
    let command = table.cli_command(request)?;
    let views = views_for(&page.document.header);
    let position = html! { details class="panel read-position" { summary { "Recorded read position" } dl {
        dt { "Generation" } dd { (&page.snapshot.read_position.index_instance) }
        dt { "Index" } dd { (page.snapshot.read_position.index) }
        dt { "Inputs" } dd { (page.snapshot.read_position.inputs) }
        dt { "Authored" } dd { (page.snapshot.read_position.authored) }
        dt { "Queries" } dd { (page.snapshot.read_position.queries) }
        dt { "Ran at" } dd { (page.snapshot.ran_at) }
        dt { "Up to date" } dd { (!polylogue_model::missing::degrades(&page.snapshot.missing)) }
    } } };
    // A target with several views has a rail: its views, and where the page
    // was read. One with a single view (a query's rows, a note) reads at
    // the full width, with the read position under its content.
    let railed = views.len() > 1;
    let body = html! {
        (missing_notice(&page.snapshot.missing, &command))
        (crate::html::document(&page.document, Some(table), html! {
            (jumps(&page.document.header, request.arguments["steps"][0]["at"].as_str()))
            (paging(page, table)?)
        })?)
        (paging(page, table)?)
        @if !railed { (position) }
    };
    let inspector = if railed {
        Some(html! {
            section class="panel" { h2 { "Views" } nav class="read-views" aria-label="Read view" { @for view in views { a href=(view_url(view)?) aria-current=[(view==page.document.header.view).then_some("page")] { (view) } } } }
            (position)
        })
    } else {
        None
    };
    let mut page = Page::new(title, &field_text(selection), &command, body);
    page.tool_call = tool_call(table, request);
    page.inspector = inspector;
    if query.is_some() {
        page.handle = Some(target.to_owned());
        page.section = Some(Section::Search);
    }
    Ok(page)
}

/// The MCP call of `request` as a view's footer shows it, for an operation
/// with an MCP surface.
pub fn tool_call(table: &OperationDeclarations, request: &RunnableRequest) -> Option<String> {
    table
        .follow_up(command_surface::Via::Mcp, request)
        .ok()
        .map(|call| field_text(&call))
}
/// The views the page's target can be read in, as docs/reading.md gives
/// what each view reads, with the page's own view always among them: the
/// switcher offers no view the target would refuse.
fn views_for(header: &polylogue_model::read::ReadHeader) -> Vec<View> {
    use polylogue_model::Reference;
    use polylogue_model::read::HeaderKind;
    let fitting: &[View] = match (Reference::parse(&header.target), &header.kind) {
        (Ok(Reference::Session(_)), _) => &[
            View::Transcript,
            View::Dialogue,
            View::Overview,
            View::Context,
            View::Tree,
            View::Changes,
            View::Live,
            View::Raw,
        ],
        (Ok(Reference::Message(_)), _) => &[
            View::Transcript,
            View::Dialogue,
            View::Context,
            View::Raw,
            View::Trace,
        ],
        (Ok(Reference::Block { .. } | Reference::ToolCall(..)), _) => {
            &[View::Transcript, View::Trace]
        }
        (Ok(Reference::Document(_)), _) | (_, HeaderKind::Document { .. }) => {
            &[View::Transcript, View::Raw]
        }
        (_, HeaderKind::Query { .. } | HeaderKind::SavedQuery(_)) => {
            &[View::Transcript, View::Dialogue]
        }
        _ => &[View::Transcript],
    };
    View::ALL
        .into_iter()
        .filter(|view| fitting.contains(view) || *view == header.view)
        .collect()
}
/// Text for the query field and the footer's MCP call: as it was sent, so
/// that sending it unchanged asks the same question. Only a character a
/// page cannot show (a control, a direction override) is written as its
/// `\uXXXX` escape, which the query language and JSON both read back.
fn field_text(selection: &str) -> String {
    use std::fmt::Write as _;
    let mut text = String::with_capacity(selection.len());
    let mut one = [0; 4];
    let mut units = [0; 2];
    for c in selection.chars() {
        let shown: &str = c.encode_utf8(&mut one);
        if crate::terminal::escape(shown).as_str() == shown {
            text.push(c);
        } else {
            for unit in c.encode_utf16(&mut units) {
                let _ = write!(text, "\\u{unit:04x}");
            }
        }
    }
    text
}
/// The ways around a long session reading besides the next page: its
/// start, its latest messages, a date, its turns and a search within it.
/// Each is the session's own `read` with a range, or a query over it.
fn jumps(header: &polylogue_model::read::ReadHeader, at: Option<&str>) -> Markup {
    let Ok(polylogue_model::Reference::Session(session)) =
        polylogue_model::Reference::parse(&header.target)
    else {
        return html! {};
    };
    if matches!(header.view, View::Overview | View::Tree | View::Live) {
        return html! {};
    }
    let session = session.to_string();
    let page = format!("/s/{}", web_shell::encode_url_component(&session));
    let view = header.view.name();
    let reading = match at {
        Some(at) => format!(
            "{page}?view={view}&at={}",
            web_shell::encode_url_component(at)
        ),
        None => format!("{page}?view={view}"),
    };
    let search = |query: String| format!("/search?q={}", web_shell::encode_url_component(&query));
    html! { nav class="read-jumps" aria-label="Places in this session" {
        a href=(&reading) { "Start" }
        a href=(format!("{reading}&last={LATEST_MESSAGES}")) { "Latest" }
        a href=(search(format!("turns where session:{session}"))) { "Turns" }
        form method="get" action=(page) {
            input type="hidden" name="view" value=(view);
            @if let Some(at) = at {
                input type="hidden" name="at" value=(at);
            }
            label { "From date " input type="date" name="from" required; }
            button { "Go" }
        }
        form method="get" action="/search" role="search" {
            label { "Find in session " input type="search" name="q" value=(format!("messages where session:{session} ")); }
            button { "Find" }
        }
    } }
}
/// How many messages the Latest link reads.
const LATEST_MESSAGES: u64 = 20;
fn paging(page: &ReadPage, table: &OperationDeclarations) -> Result<Markup, Failure> {
    Ok(html! { nav class="paging" aria-label="Content pages" {
        @if let Some(call)=&page.document.footer.previous { (paging_link(call,"Previous",false,table)?) }
        @if let Some(call)=&page.document.footer.next { (paging_link(call,"Next",true,table)?) }
    } })
}
fn paging_link(
    call: &ReadyCall,
    label: &str,
    next: bool,
    table: &OperationDeclarations,
) -> Result<Markup, Failure> {
    Ok(match reader_url(table, &call.request) {
        Ok(url) => {
            html! { a href=(url) rel=(if next {"next"}else{"prev"}) { (label) } }
        }
        Err(_) => {
            html! { span class="view-state" { (label) ": " code { (table.cli_command(&call.request)?) } } }
        }
    })
}
/// The sections the web serves, with the one this view belongs to marked.
/// A section's key is its letter after `g`.
fn navigation(current: Option<Section>) -> [web_shell::Navigation<'static>; 3] {
    [
        (Section::Home, "Home", "/", 'h'),
        (Section::Search, "Search", "/search", 's'),
        (Section::Cost, "Cost", "/cost", 'c'),
    ]
    .map(|(section, label, href, key)| web_shell::Navigation {
        label,
        href,
        key,
        current: current == Some(section),
    })
}

fn missing_notice(missing: &[Missing], command: &str) -> Markup {
    html! { @for item in missing {
        @let state = if item.is_note() { "note" } else { "behind" };
        (web_shell::values::view_state(state, &item.sentence(), command))
    } }
}

#[cfg(test)]
mod tests;
