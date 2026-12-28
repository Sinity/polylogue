//! The page by its sections: each statement with what it rests on.
use super::*;

pub(super) fn draw(view: &View<'_>) -> Result<Markup, Failure> {
    let mut parts = Vec::new();
    for (at, section) in view.sections.iter().enumerate() {
        let mut statements = Vec::new();
        for (index, statement) in view.statements.iter().enumerate() {
            if statement.section != at {
                continue;
            }
            let sources: Vec<_> = statement.evidence.iter().collect();
            statements.push(view.statement(
                index,
                view.statement_head(statement, false),
                view.evidence_block(statement, &sources),
                html! {},
            )?);
        }
        if section.heading.is_none() && statements.is_empty() {
            continue;
        }
        parts.push(
            html! { section class="theme" id=[section.heading.map(|(_, _, id)| id)] {
                (heading(section))
                @for statement in &statements { (statement) }
                @if statements.is_empty() { p class="meta" { "Nothing under this heading." } }
            } },
        );
    }
    Ok(html! { div class="themes" { @for part in parts { (part) } } })
}

/// A section's heading one level below the page's title, as deep as it was
/// written.
pub(super) fn heading(section: &Section<'_>) -> Markup {
    match section.heading {
        Some((text, level, _)) if level > 2 => html! { h3 { (text) } },
        Some((text, ..)) => html! { h2 { (text) } },
        None => html! {},
    }
}
