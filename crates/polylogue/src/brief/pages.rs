//! Pages share the directory scope and the brief's encoded byte budget.
use super::BriefContext;
use super::fit::{Item, Quote};
use crate::daemon::query::annotations;
use polylogue_model::Reference;
use polylogue_model::annotation::{AnnotationKind, LinkRole, TargetState, values};
use polylogue_model::page::{PlacedSlot, SlotBody, page_reference, reading_order};
use polylogue_model::read::{PageReview, SlotContent};
use polylogue_store::StoreError;
use polylogue_store::annotations::StoredPage;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::ops::ControlFlow;

pub(super) fn scoped(
    brief: &BriefContext<'_, '_>,
    targets: &[Reference],
) -> Result<Vec<Item<'static>>, StoreError> {
    let reader = brief.reader;
    let mut roots = BTreeSet::new();
    for target in targets {
        let flow =
            reader.visit_annotation_references_linked(target, &[LinkRole::Scope], |revision| {
                if let Some(found) = reader.annotation(&revision)?
                    && found.fact.kind == AnnotationKind::Page
                {
                    roots.insert(found.fact.root);
                }
                Ok(ControlFlow::Continue(()))
            })?;
        debug_assert!(flow.is_continue());
    }
    let mut items = Vec::new();
    for root in roots {
        let Reference::Page(address) = page_reference(&root) else {
            unreachable!()
        };
        let Some(page) = reader.page(&address)? else {
            continue;
        };
        let values::Value::Page(record) = page
            .record
            .fact
            .validate()
            .map_err(StoreError::stored_data)?
        else {
            continue;
        };
        if page.current.is_some() && record.brief != values::Brief::Off {
            items.push(entry_for(
                brief,
                &page,
                record.brief == values::Brief::Full,
            )?);
        }
    }
    Ok(items)
}

pub(super) fn entry_for(
    brief: &BriefContext<'_, '_>,
    page: &StoredPage,
    full: bool,
) -> Result<Item<'static>, StoreError> {
    let reader = brief.reader;
    let target = page_reference(&page.root);
    let caller = &brief.context.invocation().authorship.author;
    let marks = reader.seen_marks(&caller.to_string(), std::slice::from_ref(&target))?;
    let since = match marks.as_slice() {
        [mark] => Some(mark.at.authored),
        _ => None,
    };
    let slots = reading_order(
        reader
            .page_slots(&page.root)?
            .into_iter()
            .map(PlacedSlot::new)
            .collect::<Result<Vec<_>, _>>()
            .map_err(StoreError::stored_data)?,
    );
    let mut changed = 0;
    let mut sources = Vec::new();
    let mut open = Vec::new();
    let mut proposals = 0;
    let mut refs = vec![page.record.fact.reference().to_string()];
    let mut body = String::new();
    for slot in slots {
        let mut modified = slot.annotation.commit_number;
        let content = slot.body().map_err(StoreError::stored_data)?;
        match content {
            SlotBody::Heading(heading) => {
                writeln!(body, "{}", heading.text).expect("write to String");
            }
            SlotBody::Referent(Reference::Annotation(revision)) => {
                let Some(note) = reader.annotation(revision)? else {
                    continue;
                };
                modified = modified.max(note.commit_number);
                if matches!(
                    note.fact.kind,
                    AnnotationKind::Question | AnnotationKind::Goal | AnnotationKind::Problem
                ) && annotations::count(
                    reader,
                    &format!("id:{} open:true", annotations::quoted(&note.fact.id)),
                    brief.context,
                )? > 0
                {
                    open.push(note.fact.reference().to_string());
                }
                let content =
                    crate::daemon::verbs::page::annotation_content(reader, revision, false, None)
                        .map_err(|error| annotations::store_error(&error, &target.to_string()))?;
                if let SlotContent::Text {
                    annotation,
                    text,
                    author,
                    review,
                    citations,
                    accepted,
                    ..
                } = content
                {
                    let approved = if review.is_some_and(|state| state != PageReview::Accepted) {
                        if review != Some(PageReview::Rejected) {
                            proposals += 1;
                        }
                        accepted.map(|prior| {
                            (prior.annotation, prior.text, prior.author, prior.citations)
                        })
                    } else {
                        Some((annotation, text, author, citations))
                    };
                    if let Some((annotation, text, author, citations)) = approved {
                        refs.push(annotation.clone());
                        writeln!(body, "{annotation} by {author} · {text}")
                            .expect("write to String");
                        for citation in citations {
                            if citation.state == TargetState::Changed {
                                sources.push(citation.reference.clone());
                            }
                            refs.push(citation.reference);
                        }
                    }
                }
            }
            SlotBody::Referent(reference) | SlotBody::Kept(reference) => {
                refs.push(reference.to_string());
                writeln!(body, "{reference}").expect("write to String");
            }
            SlotBody::Live(query) => {
                writeln!(body, "Query {query}").expect("write to String");
            }
            SlotBody::Empty => {}
        }
        if since.is_some_and(|at| modified > at as u64) {
            changed += 1;
        }
    }
    let change = match since {
        Some(_) => format!("{changed} current slots changed since seen"),
        None if marks.is_empty() => "no seen mark".into(),
        None => "conflicting seen marks".into(),
    };
    let title = page
        .record
        .fact
        .value
        .as_ref()
        .and_then(|value| value["title"].as_str())
        .unwrap_or(page.name());
    let target = target.to_string();
    let mut item = Item::new(
        format!(
            "{title}  {target}  by {} · {} open {} · {change} · {} changed sources {} · {proposals} proposals",
            page.record.fact.author,
            open.len(),
            open.join(" "),
            sources.len(),
            sources.join(" ")
        ),
        vec![target.clone()],
    );
    if full {
        item.quotes.push(Quote {
            text: body,
            pull: format!("polylogue {target} read"),
            refs,
            ..Quote::default()
        });
    }
    Ok(item)
}
