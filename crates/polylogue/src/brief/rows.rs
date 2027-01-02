//! The brief of selected archive rows.

use super::fit::{Fitter, Item, Quote, prefix};
use super::notes::{day, eligible_revision, note_item, operator_notes, unjudged_other_annotations};
use super::{BriefContext, PreparedBrief, brief_command, first_line, page_command, pages};
use polylogue_model::{DeliveryEvent, Reference, SessionId};
use polylogue_render::commands::shell_line;
use polylogue_store::{Reader, StoreError};
use std::fmt::Write as _;
use std::path::Path;

pub(super) fn rows(
    brief: &BriefContext<'_, '_>,
    references: &[Reference],
    cwd: Option<&Path>,
    recipient: Option<&SessionId>,
    continuation: Option<&(String, String)>,
    budget: u64,
) -> Result<PreparedBrief, StoreError> {
    let BriefContext {
        reader, context, ..
    } = *brief;
    let mut fit = Fitter::new(budget, first_line("rows brief", brief.delivery_id));
    let bytes = fit.bytes();
    let mut rows = Vec::new();
    for reference in references {
        rows.push(if let Reference::Page(page) = reference {
            let stored = reader
                .page(page)?
                .ok_or_else(|| StoreError::NotFound(reference.to_string()))?;
            pages::entry_for(brief, &stored, true)?
        } else {
            Item::new(reference.to_string(), vec![reference.to_string()])
                .reading(move || row(reader, reference, bytes, context))
        });
    }
    fit.section("Selected rows:", rows, "rows", &shell_line(["REF", "read"]));
    let mut unjudged = 0;
    if !references.is_empty() {
        let mut notes = Vec::new();
        for note in operator_notes(reader, references.to_vec(), None, context)? {
            notes.push(note_item(reader, &note, true, context)?);
        }
        fit.section(
            "Decisions, findings and open ends the operator wrote or accepted:",
            notes,
            "annotations",
            &shell_line(["annotation:ID", "read"]),
        );
        unjudged = unjudged_other_annotations(reader, references, context)?;
    }
    let mut closing = format!(
        "{} rows; {unjudged} agent annotations without operator judgment.",
        references.len()
    );
    if let Some((query, cursor)) = continuation {
        write!(
            closing,
            "\nMore rows: `{}`",
            page_command(&brief_command(query, cwd, recipient), Some(cursor), budget)
        )
        .expect("writing to a String");
    }
    let mut prepared = fit.finish(DeliveryEvent::SessionBrief, &closing)?;
    prepared.empty = references.is_empty();
    prepared.next = continuation.map(|(_, cursor)| cursor.clone());
    Ok(prepared)
}

/// One selected row with its content; at most `bytes` of a document, whose
/// overflow no budget could show.
fn row(
    reader: &Reader<'_>,
    reference: &Reference,
    bytes: usize,
    context: &std::sync::Arc<polylogue_reading::operation::Context>,
) -> Result<Item<'static>, StoreError> {
    reader.check()?;
    let missing = || StoreError::NotFound(reference.to_string());
    let name = reference.to_string();
    let quoted = |line: String, text: String, more: bool| {
        Item::new(line, vec![name.clone()]).quoting(Quote {
            text,
            more,
            pull: shell_line([name.as_str(), "read"]),
            ..Quote::default()
        })
    };
    Ok(match reference {
        Reference::Message(id) => {
            let passage =
                std::rc::Rc::unwrap_or_clone(reader.passage(&id.to_string())?.ok_or_else(missing)?);
            quoted(
                format!(
                    "{}  {name}  written by {}",
                    day(passage.at, context.clock.day.zone()),
                    passage.written_by
                ),
                passage.text,
                false,
            )
        }
        Reference::Session(id) => {
            let (_, title) = reader.session_header(id)?.ok_or_else(missing)?;
            Item::new(
                format!("{}  {name}", title.as_deref().unwrap_or("untitled")),
                vec![name],
            )
        }
        Reference::Document(id) => {
            let document = reader.select_document(id)?.ok_or_else(missing)?;
            let mut text = String::new();
            document.visit_blocks(polylogue_store::read::VisitFrom::First, |_, block| {
                if let Some(part) = block.text() {
                    if !text.is_empty() {
                        text.push_str("\n\n");
                    }
                    text.push_str(prefix(
                        part,
                        bytes.saturating_sub(text.len()).saturating_add(4),
                    ));
                }
                if text.len() > bytes {
                    std::ops::ControlFlow::Break(())
                } else {
                    std::ops::ControlFlow::Continue(())
                }
            })?;
            let more = text.len() > bytes;
            quoted(name.clone(), text, more)
        }
        Reference::Annotation(revision) => {
            let annotation = reader.annotation(revision)?.ok_or_else(missing)?;
            let exact = polylogue_model::RevisionReference::exact(
                annotation.fact.root.clone(),
                annotation.fact.id.clone(),
            );
            if reader.annotation_is_unexpired(&exact, context.clock.now.into())?
                && eligible_revision(reader, &exact, context)?
            {
                note_item(reader, &annotation, true, context)?
            } else {
                Item::new(
                    format!(
                        "{name}  not shown: expired, replaced or not judged by the operator; `{}`",
                        shell_line([name.as_str(), "read"])
                    ),
                    vec![name],
                )
            }
        }
        _ => Item::new(name.clone(), vec![name]),
    })
}
