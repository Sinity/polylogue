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

pub fn read(
    page: &ReadPage,
    table: &OperationDeclarations,
    request: &RunnableRequest,
    view_url: impl Fn(View) -> Result<String, Failure>,
) -> Result<String, Failure> {
    let title = page
        .document
        .header
        .title
        .value()
        .map_or(page.document.header.target.as_str(), String::as_str);
    let mut frame = web_shell::Frame::for_request(
        web_shell::Product::Polylogue,
        title,
        "/search",
        table,
        request,
    )?;
    let selection = request
        .arguments
        .str("selection")
        .unwrap_or(&page.snapshot.query);
    let selection_display = field_text(selection);
    frame.query = &selection_display;
    frame.navigation = navigation_entries();
    frame.status = caught_up(&page.snapshot.missing);
    let body = html! {
        (missing_notice(&page.snapshot.missing, &frame.command))
        @let views = views_for(&page.document.header);
        @if views.len() > 1 { nav class="read-views" aria-label="Read view" { @for view in views { a href=(view_url(view)?) aria-current=[(view==page.document.header.view).then_some("page")] { (view) } } } }
        (jumps(&page.document.header))
        (navigation(page, table)?)
        (crate::html::document(&page.document, Some(table))?)
        (navigation(page, table)?)
        details class="read-position" { summary { "Recorded read position" } dl {
            dt { "Generation" } dd { (&page.snapshot.read_position.index_instance) }
            dt { "Index" } dd { (page.snapshot.read_position.index) }
            dt { "Inputs" } dd { (page.snapshot.read_position.inputs) }
            dt { "Authored" } dd { (page.snapshot.read_position.authored) }
            dt { "Queries" } dd { (page.snapshot.read_position.queries) }
            dt { "Ran at" } dd { (page.snapshot.ran_at) }
            dt { "Up to date" } dd { (!polylogue_model::missing::degrades(&page.snapshot.missing)) }
        } }
    };
    Ok(crate::terminal::escape(
        &frame
            .render(&body, &|body: &Markup| body.clone())
            .into_string(),
    ))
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
/// The selection for the query field: as it was sent, so that sending the
/// field unchanged asks the same question. Only a character a field cannot
/// show (a control, a direction override) is written as its `\uXXXX` escape.
fn field_text(selection: &str) -> String {
    use std::fmt::Write as _;
    let mut text = String::with_capacity(selection.len());
    let mut one = [0; 4];
    for c in selection.chars() {
        let shown: &str = c.encode_utf8(&mut one);
        if crate::terminal::escape(shown).as_str() == shown {
            text.push(c);
        } else {
            let _ = write!(text, "\\u{:04x}", c as u32);
        }
    }
    text
}
/// The ways around a long session reading besides the next page: its
/// start, its latest messages, a date, its turns and a search within it.
/// Each is the session's own `read` with a range, or a query over it.
fn jumps(header: &polylogue_model::read::ReadHeader) -> Markup {
    let Ok(polylogue_model::Reference::Session(session)) =
        polylogue_model::Reference::parse(&header.target)
    else {
        return html! {};
    };
    if matches!(header.view, View::Overview | View::Tree | View::Live) {
        return html! {};
    }
    let session = session.to_string();
    let page = format!("/s/{}", crate::html::encode_path_segment(&session));
    let view = header.view.name();
    let search = |query: String| format!("/search?q={}", crate::html::encode_path_segment(&query));
    html! { nav class="read-jumps" aria-label="Places in this session" {
        a href=(format!("{page}?view={view}")) { "Start" }
        a href=(format!("{page}?view={view}&last={LATEST_MESSAGES}")) { "Latest" }
        a href=(search(format!("turns where session:{session}"))) { "Turns" }
        form method="get" action=(page) {
            input type="hidden" name="view" value=(view);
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
fn navigation(page: &ReadPage, table: &OperationDeclarations) -> Result<Markup, Failure> {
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
/// Whether the archive this page was read from had caught up.
fn caught_up(missing: &[Missing]) -> Markup {
    html! { @if polylogue_model::missing::degrades(missing) {
        span data-state="behind" { "Catching up" }
    } @else {
        span data-state="current" { "Up to date" }
    } }
}
/// Product destinations shared by every frame, independent of archived data.
pub fn navigation_entries() -> &'static [web_shell::Navigation<'static>] {
    const ENTRIES: [web_shell::Navigation<'static>; 4] = [
        web_shell::Navigation {
            label: "Home",
            href: "/",
            key: 'h',
            current: false,
        },
        web_shell::Navigation {
            label: "Search",
            href: "/search",
            key: 's',
            current: false,
        },
        web_shell::Navigation {
            label: "Today",
            href: "/day",
            key: 'd',
            current: false,
        },
        web_shell::Navigation {
            label: "Cost and usage",
            href: "/cost",
            key: 'c',
            current: false,
        },
    ];
    &ENTRIES
}

fn missing_notice(missing: &[Missing], command: &str) -> Markup {
    html! { @for item in missing {
        @let state = if item.is_note() { "note" } else { "behind" };
        (web_shell::values::view_state(state, &item.sentence(), command))
    } }
}

#[cfg(test)]
mod tests;
