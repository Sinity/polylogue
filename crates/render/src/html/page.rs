//! A page's slots as HTML, in the linear layout. Page text is rendered as
//! Markdown with raw HTML disabled, like every text the archive holds.
use super::*;
use crate::encode::page::{absent_line, cell_text, source_line};

pub(super) fn slot(
    item: &ReadItem,
    slot: &SlotItem,
    zone: &jiff::tz::TimeZone,
    commands: Option<&OperationDeclarations>,
) -> Result<Markup, Failure> {
    Ok(
        html! { div class="page-slot" data-slot=(&slot.slot) data-position=(&slot.position) {
            @if let Some(caption) = &slot.caption { p class="caption" { (caption) } }
            @match &slot.shows {
                SlotContent::Heading { text, level } => {
                    @let tag = format!("h{}", (*level).clamp(1, 6));
                    (PreEscaped(format!("<{tag}>{}</{tag}>", escape(text))))
                },
                SlotContent::Text { annotation, annotation_kind, author, text } => {
                    div class="archived-text" { (markdown(text)) }
                    p class="source" { "— " (annotation_kind) " by " (author) " · " code { (annotation) } }
                },
                SlotContent::Excerpt { text, author, session, time, state } => {
                    blockquote { pre class="archived-text" { (text) } }
                    p class="source" { (source_line(author, session.as_deref(), time, &item.source.reference, *state, zone)) }
                },
                SlotContent::Card { card: shown } => {
                    (card(shown, zone, commands)?)
                    p class="source" { "shows " code { (&item.source.reference) } }
                },
                SlotContent::Query { query, table } => {
                    p class="query" { code { (query) } }
                    @match table {
                        ValueState::Value { value: table } => {
                            table {
                                thead { tr { @for column in &table.columns { th { (column) } } } }
                                tbody { @for cells in &table.rows { tr { @for cell in cells { td { (cell_text(cell)) } } } } }
                            }
                            @if table.more { p class="omission" { "… more " (&table.unit) " match; list them all with the query" } }
                        },
                        ValueState::Error { reason } | ValueState::Unavailable { reason } => {
                            p class="error" { "the query did not run: " (reason) }
                        },
                        _ => { p class="error" { "the query has no answer" } },
                    }
                },
                SlotContent::Absent { state, reason } => {
                    aside class="indicator" { (absent_line(&item.source.reference, *state, reason.as_deref())) }
                },
            }
            p class="slot-reference" { code { (&slot.slot) } }
        } },
    )
}
