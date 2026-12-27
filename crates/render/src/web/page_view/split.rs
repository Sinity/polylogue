//! The page as a list of statements beside the evidence of the selected
//! one. Every pane is on the page, so moving through the list asks for
//! nothing.
use super::*;

pub(super) fn draw(view: &View<'_>) -> Result<Markup, Failure> {
    let zone = view.rendering.zone;
    let open = view.selected.unwrap_or(0);
    let mut panes = Vec::new();
    for (index, statement) in view.statements.iter().enumerate() {
        let sources: Vec<_> = statement.evidence.iter().collect();
        let words = html! { div class="said" { (view.statement_text(statement)?) (view.context(statement)) } };
        let evidence = html! {
            (view.evidence_block(statement, &sources))
            @if sources.is_empty() && matches!(statement.slot.shows, SlotContent::Text { .. }) { p class="meta" { "It cites nothing." } }
        };
        panes.push(html! { section class="pane" id=(statement.id) data-pane=(statement.id) hidden[index != open]
            aria-label=(clipped(&statement.name(), 80)) {
            (view.statement_head(statement, true))
            @if view.look().is("lead", "evidence") { (evidence) (words) } @else { (words) (evidence) }
        } });
    }
    Ok(html! { div class="split" {
        nav class="outline" aria-label="Statements" { @for (at, section) in view.sections.iter().enumerate() {
            @let listed: Vec<_> = view.statements.iter().enumerate().filter(|(_, one)| one.section == at).collect();
            @if section.heading.is_some() { (themes::heading(section)) }
            @if listed.is_empty() && section.heading.is_some() { p class="meta" { "Nothing under this heading." } }
            @if !listed.is_empty() { ul { @for (index, statement) in listed {
                li data-row tabindex="-1" data-statement=(statement.id) aria-current=[(index == open).then_some("true")] {
                    a href=(view.address.selecting(statement.id)) data-selects=(statement.id) { (clipped(&statement.name(), 160)) }
                    p class="meta" {
                        (statement.kind())
                        @if !statement.evidence.is_empty() { " · " (counted(statement.evidence.len(), "cited place", "cited places")) }
                        @if let Some(at) = statement.first_at() { " · " (local_day(at, zone)) }
                        @if statement.evidence.iter().any(Evidence::moved) { " · " span class="standing" { "a source changed" } }
                    }
                }
            } } }
        } }
        div class="panes" { @for pane in panes { (pane) } }
    } })
}
