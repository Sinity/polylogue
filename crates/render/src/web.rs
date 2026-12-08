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
use serde_json::Value;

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
    // JSON escapes keep controls visible as `\uXXXX` in the query field.
    let selection_display = crate::terminal::json(&Value::String(selection.into()), false);
    frame.query = &selection_display[1..selection_display.len() - 1];
    frame.navigation = navigation_entries();
    frame.status = caught_up(&page.snapshot.missing);
    let body = html! {
        (missing_notice(&page.snapshot.missing, &frame.command))
        @let views = views_for(&page.document.header);
        @if views.len() > 1 { nav class="read-views" aria-label="Read view" { @for view in views { a href=(view_url(view)?) aria-current=[(view==page.document.header.view).then_some("page")] { (view) } } } }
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
    const ENTRIES: [web_shell::Navigation<'static>; 3] = [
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
