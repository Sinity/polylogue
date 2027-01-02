//! The authored notes a brief carries: which ones, and how one is listed.

use super::fit::{Item, Quote};
use crate::daemon::query::annotations;
use polylogue_model::annotation::{Annotation, AnnotationKind};
use polylogue_model::{Reference, Timestamp};
use polylogue_render::commands::shell_line;
use polylogue_store::{Reader, StoreError};
use std::sync::Arc;

type Context = Arc<polylogue_reading::operation::Context>;

/// Notes a brief carries: the operator's, and agents' the operator
/// accepted.
pub(super) fn operator_note_ids(
    reader: &Reader<'_>,
    targets: Vec<Reference>,
    after_seq: Option<i64>,
    context: &Context,
) -> Result<Vec<polylogue_model::RevisionReference>, StoreError> {
    // Directory briefs expand many individual sessions. Rule out empty
    // selections on the same snapshot before compiling the eligibility query.
    if let [target @ Reference::Session(_)] = targets.as_slice()
        && reader
            .visit_annotation_references_linked(
                target,
                &[polylogue_model::annotation::LinkRole::About],
                |_| Ok(std::ops::ControlFlow::Break(())),
            )?
            .is_continue()
    {
        return Ok(Vec::new());
    }
    let now: Timestamp = context.clock.now.into();
    let kinds = [
        AnnotationKind::Correction,
        AnnotationKind::Lesson,
        AnnotationKind::Handoff,
        AnnotationKind::Decision,
        AnnotationKind::Problem,
        AnnotationKind::Goal,
        AnnotationKind::Question,
        AnnotationKind::Finding,
    ]
    .map(|k| format!("kind:{}", k.as_str()))
    .join(" OR ");
    let mut conditions = format!(
        "{} current:true ({kinds}) (author:operator OR (agent:true judged:accepted))",
        annotations::about(&targets)
    );
    if let Some(after) = after_seq {
        conditions.push_str(&format!(" write_counter > {after}"));
    }
    let mut eligible = Vec::new();
    for reference in annotations::ids(reader, &conditions, context)? {
        if reader.annotation_is_unexpired(&reference, now)? {
            eligible.push(reference);
        }
    }
    Ok(eligible)
}

/// A contrary revision linked to a selected note needs its own eligibility proof.
pub(super) fn eligible_revision(
    reader: &Reader<'_>,
    reference: &polylogue_model::RevisionReference,
    context: &Context,
) -> Result<bool, StoreError> {
    let Some(id) = &reference.revision else {
        return Ok(false);
    };
    Ok(annotations::ids(
        reader,
        &format!(
            "id:{} current:true (author:operator OR (agent:true judged:accepted))",
            annotations::quoted(id)
        ),
        context,
    )?
    .contains(reference))
}

/// Bodies of the eligible notes on an already selected session.
pub(super) fn operator_notes(
    reader: &Reader<'_>,
    targets: Vec<Reference>,
    after_seq: Option<i64>,
    context: &Context,
) -> Result<Vec<Annotation>, StoreError> {
    operator_note_ids(reader, targets, after_seq, context)?
        .into_iter()
        .map(|reference| selected_note(reader, &reference))
        .collect()
}

pub(super) fn selected_note(
    reader: &Reader<'_>,
    reference: &polylogue_model::RevisionReference,
) -> Result<Annotation, StoreError> {
    reader
        .annotation(reference)?
        .ok_or_else(|| StoreError::NotFound(format!("selected annotation {reference}")))
}

/// Agent-written notes here the operator has not judged yet.
pub(super) fn unjudged_other_annotations(
    reader: &Reader<'_>,
    targets: &[Reference],
    context: &Context,
) -> Result<u64, StoreError> {
    annotations::count(
        reader,
        &format!(
            "{} NOT author:operator judged:unknown",
            annotations::about(targets)
        ),
        context,
    )
}

/// A clock time in the logical-day zone with its offset, to the minute.
pub(super) fn day(t: Option<Timestamp>, zone: &jiff::tz::TimeZone) -> String {
    t.map(|t| polylogue_model::local_minute(t, zone))
        .unwrap_or_else(|| "unknown time".into())
}

/// A note's line, without its text: when, what kind, by whom, about what.
fn note_line(note: &Annotation, judged: bool, zone: &jiff::tz::TimeZone) -> String {
    let fact = &note.fact;
    let about: Vec<String> = fact.about().map(ToString::to_string).collect();
    let judgment = match (&fact.author, judged) {
        (polylogue_model::Author::Operator, _) => "",
        (_, true) => ", accepted by the operator",
        (_, false) => ", not judged by the operator",
    };
    format!(
        "{}  [{}] by {} via {}{judgment}, about {}  {}",
        day(fact.created_at, zone),
        fact.key.as_deref().unwrap_or(fact.kind.as_str()),
        fact.author,
        fact.via.as_str(),
        about.join(", "),
        fact.reference()
    )
}

/// A note as a brief lists it: its line, then what contradicts it, then its
/// own text. `judged` says that the operator wrote or accepted it.
pub(super) fn note_item(
    reader: &Reader<'_>,
    note: &Annotation,
    judged: bool,
    context: &Context,
) -> Result<Item<'static>, StoreError> {
    use polylogue_model::annotation::LinkRole;
    let zone = context.clock.day.zone();
    let reference = note.fact.reference();
    let mut contrary = Vec::new();
    // The callback collects all links and never requests an early stop.
    let _flow: std::ops::ControlFlow<()> = reader.visit_annotation_references_linked(
        &reference,
        &[LinkRole::Challenges, LinkRole::Corrects],
        |annotation| {
            contrary.push(annotation);
            Ok(std::ops::ControlFlow::Continue(()))
        },
    )?;
    let quote = |note: &Annotation, label| Quote {
        label,
        text: note.fact.text().unwrap_or("").into(),
        pull: shell_line([&note.fact.reference().to_string(), "read"]),
        ..Quote::default()
    };
    let mut item = Item::new(note_line(note, judged, zone), Vec::new());
    let mut not_shown = Vec::new();
    for revision in contrary {
        if !reader.annotation_is_unexpired(&revision, context.clock.now.into())? {
            continue;
        }
        if !eligible_revision(reader, &revision, context)? {
            let reference = Reference::Annotation(revision).to_string();
            not_shown.push(format!("`{}`", shell_line([reference.as_str(), "read"])));
            item.refs.push(reference);
            continue;
        }
        let correction = selected_note(reader, &revision)?;
        item.refs.push(correction.fact.reference().to_string());
        item.quotes.push(quote(
            &correction,
            Some(format!(
                "contradicted by  {}",
                note_line(&correction, true, zone)
            )),
        ));
    }
    if !not_shown.is_empty() {
        item.facts.push(format!(
            "contradicted by {} not judged by the operator: {}",
            not_shown.len(),
            not_shown.join(", ")
        ));
    }
    let label = (!item.quotes.is_empty()).then(|| "the note itself".into());
    item.quotes.push(quote(note, label));
    item.refs.push(reference.to_string());
    Ok(item)
}
