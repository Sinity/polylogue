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

/// Browser copies cannot assume a local default or reveal the server's path.
/// Uppercase is deliberately outside the corpus name grammar.
pub fn cli_command(
    table: &OperationDeclarations,
    request: &RunnableRequest,
) -> Result<String, Failure> {
    crate::commands::request_template(table, request)
}

pub mod page_view;

/// The navigation's sections, for the one a view belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Section {
    Home,
    Search,
    Cost,
    Day,
    Waiting,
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
                .render(&self.body, &|body: &Markup| html! {
                    nav aria-label="Saved work" {
                        a href="/search?q=saved" { "Saved searches" } " · "
                        a href="/search?q=results" { "Snapshots" } " · "
                        a href="/search?q=annotations" { "Notes" } " · "
                        a href="/search?q=pages" { "Pages" }
                    }
                    (body) details { summary { "CLI templates · choose this archive before running" } "Replace " code { "--corpus CHOOSE" } " with " code { "--corpus NAME" } " or " code { "--archive PATH" } " for this archive. Use the same connection for MCP." } script type="module" src="/assets/reader.js" {} })
                .into_string(),
        )
    }
}

pub fn read(
    page: &ReadPage,
    table: &OperationDeclarations,
    request: &RunnableRequest,
    views: &[(View, ReadyCall)],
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
    let command = cli_command(table, request)?;
    let position = html! { details class="panel read-position" { summary { "Recorded read position" } dl {
        dt { "Generation" } dd { (&page.snapshot.read_position.index_instance) }
        dt { "Index" } dd { (page.snapshot.read_position.index) }
        dt { "Inputs" } dd { (page.snapshot.read_position.inputs) }
        dt { "Authored" } dd { (page.snapshot.read_position.authored) }
        dt { "Queries" } dd { (page.snapshot.read_position.queries) }
        dt { "Ran at" } dd { (page.snapshot.ran_at) }
        dt { "Up to date" } dd { (page.snapshot.missing.is_empty()) }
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
            section class="panel" { h2 { "Views" } nav class="read-views" aria-label="Read view" { @for (view, call) in views {
                a href=(reader_url(table, &call.request)?) aria-current=[(*view==page.document.header.view).then_some("page")] { (view) }
            } } }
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
/// Text for the query field and the footer's MCP call: as it was sent, so
/// that sending it unchanged asks the same question. Only a character a
/// page cannot show (a control, a direction override) is written as its
/// `\uXXXX` escape, which the query language and JSON both read back.
fn field_text(selection: &str) -> String {
    use std::fmt::Write as _;
    let mut text = String::with_capacity(selection.len());
    let mut units = [0; 2];
    for c in selection.chars() {
        if matches!(c, '\n' | '\t') || !crate::terminal::is_control(c) {
            text.push(c);
        } else {
            for unit in c.encode_utf16(&mut units) {
                write!(text, "\\u{unit:04x}").expect("writing to a String");
            }
        }
    }
    text
}
/// The query pairs of a reading's options other than its range: what the
/// header says was executed, or the view and literal `at` of a page that
/// does not say.
fn kept_options(
    header: &polylogue_model::read::ReadHeader,
    at: Option<&str>,
) -> Vec<(&'static str, String)> {
    let mut kept = vec![("view", header.view.name().to_owned())];
    let Some(options) = header.options.as_deref() else {
        kept.extend(at.map(|at| ("at", at.to_owned())));
        return kept;
    };
    if let Some(at) = &options.at {
        kept.push(("at", String::from(at.clone())));
    }
    kept.extend(options.show.iter().map(|kind| ("show", kind.clone())));
    kept.extend(options.hide.iter().map(|kind| ("hide", kind.clone())));
    kept.extend(
        options
            .alternate
            .iter()
            .map(|alternate| ("alternate", alternate.clone())),
    );
    if options.beside {
        kept.push(("beside", "true".to_owned()));
    }
    if options.physical {
        kept.push(("physical", "true".to_owned()));
    }
    if options.neutral_names {
        kept.push(("neutral_names", "true".to_owned()));
    }
    kept
}

/// The ways around a long session reading besides the next page: its
/// start, its latest messages, a date, its turns and a search within it.
/// Each is the session's own `read` with only its range replaced: the
/// reading's view, display choices and resolved `at` are kept.
fn jumps(header: &polylogue_model::read::ReadHeader, at: Option<&str>) -> Markup {
    let Ok(polylogue_model::Reference::Session(session)) =
        polylogue_model::Reference::parse(&header.target)
    else {
        return html! {};
    };
    if matches!(
        header.view,
        View::Overview | View::Tree | View::Time | View::Live
    ) {
        return html! {};
    }
    let session = session.to_string();
    let page = format!("/s/{}", web_shell::encode_url_component(&session));
    let kept = kept_options(header, at);
    let reading = format!(
        "{page}?{}",
        kept.iter()
            .map(|(name, value)| format!("{name}={}", web_shell::encode_url_component(value)))
            .collect::<Vec<_>>()
            .join("&")
    );
    let search = |query: String| format!("/search?q={}", web_shell::encode_url_component(&query));
    html! { nav class="read-jumps" aria-label="Places in this session" {
        a href=(&reading) { "Start" }
        a href=(format!("{reading}&last={LATEST_MESSAGES}")) { "Latest" }
        a href=(search(format!("turns where session:{session}"))) { "Turns" }
        form method="get" action=(page) {
            @for (name, value) in &kept {
                input type="hidden" name=(name) value=(value);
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
            html! { span class="view-state" { (label) ": " code { (cli_command(table, &call.request)?) } } }
        }
    })
}
/// The sections the web serves, with the one this view belongs to marked.
/// A section's key is its letter after `g`.
fn navigation(current: Option<Section>) -> [web_shell::Navigation<'static>; 5] {
    [
        (Section::Home, "Home", "/", 'h'),
        (Section::Search, "Search", "/search", 's'),
        (Section::Day, "Day", "/day", 'd'),
        (Section::Waiting, "Waiting", "/waiting", 'w'),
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
        (web_shell::values::view_state("behind", &item.sentence(), command))
    } }
}

#[cfg(test)]
mod tests;
