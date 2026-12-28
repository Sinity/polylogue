//! A page's slots as HTML, in the linear layout. Page text is rendered as
//! Markdown with raw HTML disabled, like every text the archive holds.
use super::*;
use crate::encode::page::{
    absent_line, cell_text, citation_lines, preview_omission, query_action, query_label, slot_text,
    source_line,
};

pub(crate) fn slot(
    item: &ReadItem,
    slot: &SlotItem,
    rendering: &Rendering<'_>,
) -> Result<Markup, Failure> {
    let zone = rendering.zone;
    Ok(
        html! { div class="page-slot" data-slot=(&slot.slot) data-position=(&slot.position) {
            @if let Some(caption) = &slot.caption { p class="caption" { (caption) } }
            @match &slot.shows {
                SlotContent::Heading { text, level } => {
                    @let tag = format!("h{}", (*level).clamp(1, 6));
                    (PreEscaped(format!("<{tag}>{}</{tag}>", escape(text))))
                },
                SlotContent::Text { annotation, annotation_kind, author, text, citations, review, accepted, .. } => {
                    @if let Some(state)=review {p class="review" {(state.label())}}
                    @let shown = slot_text(text, *review, accepted.as_deref());
                    @if *review==Some(polylogue_model::read::PageReview::Rejected) {
                        @if let Some(text) = &shown { details {summary {"Show " (annotation)} (markdown(text))} }
                    } @else {
                    @if let Some(prior)=accepted {
                        p {"Accepted text · " (prior.annotation)}
                        @if let Some(text) = &shown { pre class="archived-text" { (text) } }
                    } @else if let Some(text) = &shown { div class="archived-text" { (markdown(text)) } }
                    p class="source" { "— " (annotation_kind) " by " (author) " · " code { (annotation) } }
                    @if !citations.is_empty() {
                        aside class="citations" { @for line in citation_lines(citations) { p { (line) } } }
                    }
                    }
                },
                SlotContent::Excerpt { text, author, session, time, state } => {
                    @if !text.is_empty() { blockquote { pre class="archived-text" { (text) } } }
                    p class="source" { (source_line(author, session.as_deref(), time, &item.source.reference, *state, zone)) }
                },
                SlotContent::Card { card: shown } => {
                    (card(shown, rendering)?)
                    p class="source" { "shows " code { (&item.source.reference) } }
                },
                SlotContent::Query { query, evaluation, table, open } => {
                    p class="query" { (query_label(evaluation)) " " code { (query) } }
                    @match table {
                        ValueState::Value { value: table } => {
                            @if table.rows.is_empty() && !table.more && table.incomplete.is_empty() {
                                p { "No rows." }
                            } @else if !table.rows.is_empty() {
                                @let has_ref = table.rows.iter().any(|row| row.reference.is_some());
                                table {
                                    thead { tr {
                                        @for column in &table.columns { th { (column) } }
                                        @if has_ref { th { "Reference" } }
                                    } }
                                    tbody { @for row in &table.rows { tr {
                                        @for cell in &row.cells { td { (cell_text(cell)) } }
                                        @if has_ref {
                                            td { @if let Some(row_ref) = &row.reference {
                                                (reference(&row_ref.to_string(), rendering))
                                            } }
                                        }
                                    } } }
                                }
                            }
                            @if table.more { p class="omission" { (preview_omission(evaluation)) } }
                            @for note in table.notes.iter().chain(&table.incomplete) {
                                p class="omission" { (note) }
                            }
                        },
                        ValueState::Error { reason } | ValueState::Unavailable { reason } => {
                            p class="error" { "Preview unavailable: " (reason) }
                        },
                        _ => { p class="error" { "The preview has no answer." } },
                    }
                    @if let Some(url) = rendering.commands.and_then(|commands| crate::ready::reader_url(commands, &open.request).ok()) {
                        p { a class="ready-call" href=(url) { (query_action(evaluation)) } }
                    }
                },
                SlotContent::Absent { state, reason } => {
                    aside class="indicator" { (absent_line(&item.source.reference, *state, reason.as_deref())) }
                },
                SlotContent::Unsupported { reason } => {
                    aside class="indicator" { "Unsupported slot: " (reason) }
                },
            }
            p class="slot-reference" { code { (&slot.slot) } }
        } },
    )
}
