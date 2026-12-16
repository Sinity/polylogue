//! Page work done by the line's ordinary verbs on a `page:` selection:
//! `note` writes the page record, a heading or a note placed in a section,
//! `save page:NAME` places rows, `edit` retitles and renames, `withdraw`
//! takes the page back and `read` renders it. A page is annotations only, so
//! each of these is an ordinary authored request (docs/pages.md).
mod read;

use super::annotate::{PreviousWrite, unproved_receipt, write_once};
use super::{Selection, StepDone};
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use crate::protocol::not_built;
use crate::protocol::steps::{EditStep, NoteStep, SaveStep};
use polylogue_model::annotation::values::{
    self, Brief, Heading, Layout, Page, Slot, SlotForm, valid_page_name,
};
use polylogue_model::annotation::{
    Annotation, AnnotationKind, AnnotationPatch, Change, LinkRole, NewAnnotation, NewAnnotationLink,
};
use polylogue_model::page::{
    Append, Destination, Display, Items, PlacedSlot, SlotBody, default_page, page_reference,
    page_statement, write_id,
};
use polylogue_model::user::{StepWrite, UserWrite};
use polylogue_model::{Reference, RevisionReference};
use polylogue_store::{Reader, annotations::StoredPage};
pub(crate) use read::read;

/// The page a line selects, when its selection is one `page:` reference.
pub(crate) fn selected(selection: &Selection) -> Result<Option<&RevisionReference>, Failure> {
    let Ok(references) = selection.references() else {
        return Ok(None);
    };
    match references {
        [Reference::Page(page)] => Ok(Some(page)),
        references
            if references
                .iter()
                .any(|reference| matches!(reference, Reference::Page(_))) =>
        {
            Err(Failure::bad_request(
                "a page verb acts on one page: name one page:NAME",
            ))
        }
        _ => Ok(None),
    }
}

fn printed(page: &RevisionReference) -> String {
    Reference::Page(page.clone()).to_string()
}

/// The page a write names: the page itself, not one revision of its record,
/// and not withdrawn.
fn stored(reader: &Reader<'_>, page: &RevisionReference) -> Result<Option<StoredPage>, Failure> {
    let found = named_page(reader, page)?;
    if let Some(found) = &found
        && found.current.is_none()
    {
        return Err(withdrawn_page(found));
    }
    Ok(found)
}

/// The page a write names, which is the page and never one revision of its
/// record.
fn named_page(
    reader: &Reader<'_>,
    page: &RevisionReference,
) -> Result<Option<StoredPage>, Failure> {
    if page.revision.is_some() {
        return Err(Failure::bad_request(format!(
            "{} names one revision of a page record, which is read; a write names the page",
            printed(page)
        )));
    }
    Ok(reader.page(page)?)
}

fn withdrawn_page(found: &StoredPage) -> Failure {
    Failure::refused(format!(
        "{} is withdrawn and takes no writes; withdraw its withdrawal to restore it, or make a new page of that name with note TITLE --as page",
        page_reference(&found.root)
    ))
}

/// The rows an annotation is about, each page among them by its root: the
/// form every stored reference to a page holds, so a rename breaks none. A
/// name no page has stays as written and attaches when the page is made.
pub(crate) fn stored_references(
    rows: &[Reference],
    reader: &Reader<'_>,
) -> Result<Vec<Reference>, Failure> {
    rows.iter()
        .map(|row| match row {
            Reference::Page(page) if page.revision.is_none() => Ok(reader
                .page(page)?
                .map_or_else(|| row.clone(), |found| page_reference(&found.root))),
            other => Ok(other.clone()),
        })
        .collect()
}

/// A name a new page may take.
fn new_name(page: &RevisionReference) -> Result<&str, Failure> {
    if page.revision.is_some() || !valid_page_name(&page.root) {
        return Err(Failure::bad_value(format!(
            "{} is not a page name: use lowercase words joined by `-`, grouped by `/`, such as page:morrow/architecture",
            printed(page)
        )));
    }
    Ok(&page.root)
}

fn named<T: polylogue_model::StoredName>(option: &str, value: &str) -> Result<T, Failure> {
    T::from_name(value)
        .ok_or_else(|| Failure::bad_value(format!("--{option} {value:?} is not one of its values")))
}

/// `note TITLE --as page` on `page:NAME`: the page record. It revises the
/// current page of that name, and otherwise makes the page.
pub(crate) fn write_record(
    step: &NoteStep,
    page: &RevisionReference,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    write_once(call, |reader, previous| {
        Ok(UserWrite::Assert {
            annotations: vec![record_statement(step, page, reader, previous, call)?],
        })
    })
}

fn record_statement(
    step: &NoteStep,
    page: &RevisionReference,
    reader: &Reader<'_>,
    previous: Option<PreviousWrite<'_>>,
    call: &Call<'_>,
) -> Result<NewAnnotation, Failure> {
    let NoteStep {
        text,
        kind: _,
        check: _,
        expect: _,
        key,
        evidence,
        replies_to,
        supports,
        challenges,
        qualifies,
        corrects,
        derived_from,
        blocks,
        scope,
        valid_until,
        section,
        level,
        layout,
        brief,
    } = step;
    if key.is_some()
        || valid_until.is_some()
        || section.is_some()
        || level.is_some()
        || [
            evidence,
            replies_to,
            supports,
            challenges,
            qualifies,
            corrects,
            derived_from,
            blocks,
        ]
        .iter()
        .any(|references| !references.is_empty())
    {
        return Err(Failure::bad_request(
            "note --as page takes the title and --layout, --brief and --scope",
        ));
    }
    let layout = layout
        .as_deref()
        .map(|value| named::<Layout>("layout", value))
        .transpose()?;
    let brief = brief
        .as_deref()
        .map(|value| named::<Brief>("brief", value))
        .transpose()?;
    // Only a current page holds its name. The name a page carried before a
    // rename, and the name of a withdrawn page, are free: a page record on
    // one makes another page, never a rename back or a restore. A withdrawn
    // page named by its root is that page, which takes no writes.
    let current = match previous {
        Some(previous) => recorded_page_base(reader, page, previous, call)?,
        None => match named_page(reader, page)? {
            Some(found) if found.current.is_none() && found.root == page.root => {
                return Err(withdrawn_page(&found));
            }
            Some(found) if found.earlier_name.is_none() => found.current,
            _ => None,
        },
    };
    let fresh = || Page {
        title: text.clone(),
        layout: layout.unwrap_or(Layout::Linear),
        template: None,
        params: None,
        brief: brief.unwrap_or(Brief::Contents),
    };
    let base = current.as_ref().map(|row| row.fact.reference());
    let (name, value) = match current {
        Some(current) => {
            // A record this build cannot read is replaced whole.
            let value = match current.fact.validate() {
                Ok(values::Value::Page(mut value)) => {
                    value.title.clone_from(text);
                    value.layout = layout.unwrap_or(value.layout);
                    value.brief = brief.unwrap_or(value.brief);
                    *value
                }
                _ => fresh(),
            };
            (current.fact.key.unwrap_or_default(), value)
        }
        None => (new_name(page)?.to_owned(), fresh()),
    };
    let mut statement = page_statement(&name, &value);
    // A live retitle inherits fields from this exact base. An unsealed
    // historical assertion may have recorded only the implicit revision.
    if let Some(reference) = base
        && previous.is_none_or(|previous| {
            matches!(previous.write, UserWrite::Assert { annotations }
                if annotations.first().and_then(|statement| statement_link(statement, LinkRole::Revises)).is_some())
        })
    {
        statement.links.push(NewAnnotationLink {
            role: LinkRole::Revises,
            reference,
        });
    }
    for text in scope {
        statement.links.push(NewAnnotationLink {
            role: LinkRole::Scope,
            reference: Reference::parse(text).map_err(Failure::bad_value)?,
        });
    }
    Ok(statement)
}

/// The written edition names the exact base from which the original Page
/// record inherited its layout and other fields.
fn recorded_page_base(
    reader: &Reader<'_>,
    selected: &RevisionReference,
    previous: PreviousWrite<'_>,
    call: &Call<'_>,
) -> Result<Option<Annotation>, Failure> {
    let [Reference::Annotation(written)] = previous.written else {
        return Err(unproved_receipt(call));
    };
    let edition = reader
        .annotation(written)?
        .filter(|ann| ann.fact.kind == AnnotationKind::Page)
        .ok_or_else(|| unproved_receipt(call))?;
    let mut bases = edition
        .fact
        .links
        .iter()
        .filter(|link| link.role == LinkRole::Revises);
    match (bases.next(), bases.next()) {
        (None, None)
            if selected.revision.is_none()
                && edition.fact.key.as_ref() == Some(&selected.root)
                && reader.page_name_has_unique_root(&selected.root, &edition.fact.root)? =>
        {
            Ok(None)
        }
        (Some(link), None) => {
            let Reference::Annotation(base) = &link.reference else {
                return Err(unproved_receipt(call));
            };
            let base = reader
                .annotation(base)?
                .filter(|ann| ann.fact.kind == AnnotationKind::Page)
                .ok_or_else(|| unproved_receipt(call))?;
            if selected.revision.is_some()
                || !recorded_name(reader, &selected.root, &base)?
                || !reader.historical_annotation_base_is_unique(
                    &RevisionReference::exact(base.fact.root.clone(), base.fact.id.clone()),
                    previous.written,
                )?
            {
                return Err(unproved_receipt(call));
            }
            Ok(Some(base))
        }
        _ => Err(unproved_receipt(call)),
    }
}

fn named_record(name: &str, page: &Annotation) -> bool {
    page.fact.kind == AnnotationKind::Page
        && (page.fact.root == name || page.fact.key.as_deref() == Some(name))
}

fn recorded_name(reader: &Reader<'_>, name: &str, page: &Annotation) -> Result<bool, Failure> {
    Ok(named_record(name, page)
        && (page.fact.root == name || reader.page_name_has_unique_root(name, &page.fact.root)?))
}

/// Bind an existing destination by root. Only an absent name permits
/// creation. The writer chooses the heading and order under its transaction.
fn append(
    call: &Call<'_>,
    page: &RevisionReference,
    section: Option<&str>,
    items: impl Fn(&Reader<'_>, Option<&[NewAnnotation]>) -> Result<Items, Failure>,
) -> Result<StepDone, Failure> {
    if section.is_some_and(|title| title.trim().is_empty()) {
        return Err(Failure::bad_value("--section needs a heading's title"));
    }
    write_once(call, |reader, previous| {
        if let Some(previous) = previous {
            let UserWrite::Assert { annotations } = previous.write else {
                return Err(unproved_receipt(call));
            };
            let items = items(reader, Some(annotations))?;
            return recorded_append(reader, call, page, section, items, annotations)
                .map(StepWrite::Ready);
        }
        let destination = match stored(reader, page)? {
            Some(found) => Destination::Existing(found.root),
            None => Destination::Ensure(new_name(page)?.to_owned()),
        };
        Ok(StepWrite::Append(Append {
            destination,
            section: section.map(str::to_owned),
            items: items(reader, None)?,
        }))
    })
}

/// Unsealed history must prove the selected Page, optional heading and
/// every submitted body using only the positions the child recorded.
fn recorded_append(
    reader: &Reader<'_>,
    call: &Call<'_>,
    page: &RevisionReference,
    section: Option<&str>,
    items: Items,
    statements: &[NewAnnotation],
) -> Result<UserWrite, Failure> {
    let conflict = || unproved_receipt(call);
    if page.revision.is_some() {
        return Err(conflict());
    }
    let prefix_len = statements
        .len()
        .checked_sub(items.count())
        .ok_or_else(conflict)?;
    let (mut prefix, own) = statements.split_at(prefix_len);
    let first = own.last().ok_or_else(conflict)?;
    let Some(Reference::Page(destination)) = statement_link(first, LinkRole::SlotOf) else {
        return Err(conflict());
    };
    if destination.revision.is_some() {
        return Err(conflict());
    }
    let id = |n| write_id(call.request_id, n, statements.len());
    let mut annotations = Vec::with_capacity(statements.len());
    if prefix
        .first()
        .is_some_and(|ann| ann.kind == AnnotationKind::Page)
    {
        if destination.root != id(1) {
            return Err(conflict());
        }
        annotations.push(default_page(new_name(page)?));
        prefix = &prefix[1..];
    } else if !recorded_target(reader, page, destination)? {
        return Err(conflict());
    }
    let parent = match (
        prefix,
        section,
        slot_value(first).ok_or_else(conflict)?.parent,
    ) {
        ([], None, None) => None,
        ([], Some(title), Some(Reference::Annotation(parent))) => {
            if !recorded_heading(reader, &parent.root, destination, title)? {
                return Err(conflict());
            }
            Some(parent.root)
        }
        ([heading], Some(title), Some(Reference::Annotation(parent)))
            if parent.root == id(prefix_len) =>
        {
            annotations.push(Display::default().slot(
                &destination.root,
                None,
                slot_value(heading).ok_or_else(conflict)?.position,
                None,
                SlotBody::Heading(&Heading {
                    text: title.into(),
                    level: 2,
                }),
            ));
            Some(parent.root)
        }
        _ => return Err(conflict()),
    };
    let slot_count = if matches!(items, Items::Note(_)) {
        1
    } else {
        items.count()
    };
    let mut positions = own[own.len() - slot_count..]
        .iter()
        .map(|ann| {
            slot_value(ann)
                .map(|slot| slot.position)
                .ok_or_else(conflict)
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter();
    annotations.extend(items.statements(
        &destination.root,
        parent.as_deref(),
        &id(prefix_len + 1),
        || positions.next().expect("one archived position per slot"),
    ));
    Ok(UserWrite::Assert { annotations })
}

fn statement_link(statement: &NewAnnotation, role: LinkRole) -> Option<&Reference> {
    let mut links = statement.links.iter().filter(|link| link.role == role);
    let link = links.next()?;
    links.next().is_none().then_some(&link.reference)
}

fn slot_value(statement: &NewAnnotation) -> Option<Slot> {
    match values::decode(
        statement.kind,
        statement.key.as_deref(),
        statement.value.as_ref(),
    )
    .ok()?
    {
        values::Value::Slot(slot) => Some(*slot),
        _ => None,
    }
}

fn recorded_heading(
    reader: &Reader<'_>,
    id: &str,
    page: &RevisionReference,
    title: &str,
) -> Result<bool, Failure> {
    let Some(annotation) = reader.annotation(&RevisionReference::exact(id.into(), id.into()))?
    else {
        return Ok(false);
    };
    if !annotation.fact.links.iter().any(|link| {
        link.role == LinkRole::SlotOf
            && matches!(&link.reference, Reference::Page(found) if found == page)
    }) {
        return Ok(false);
    }
    let title = title.to_lowercase();
    let titled = |annotation| {
        PlacedSlot::new(annotation).is_ok_and(|slot| {
            matches!(slot.body(), Ok(SlotBody::Heading(heading))
            if heading.text.to_lowercase() == title)
        })
    };
    if !titled(annotation) {
        return Ok(false);
    }
    Ok(!reader
        .page_slot_editions(&page.root)?
        .into_iter()
        .any(|edition| edition.fact.root != id && titled(edition)))
}

/// `note TITLE --as heading` on a page: a heading slot, under the heading
/// `--section` names or at the top of the page.
pub(crate) fn write_heading(
    step: &NoteStep,
    page: &RevisionReference,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    let level = step.level.unwrap_or(2);
    if step.text.trim().is_empty() || !(1..=6).contains(&level) {
        return Err(Failure::bad_value(
            "note --as heading takes the section's title and --level 1 to 6",
        ));
    }
    if step.layout.is_some() || step.brief.is_some() {
        return Err(Failure::bad_request(
            "--layout and --brief belong to note --as page",
        ));
    }
    append(call, page, step.section.as_deref(), |_, _| {
        Ok(Items::Heading(Heading {
            text: step.text.clone(),
            level,
        }))
    })
}

/// `note TEXT --section S` on a page: the note, about the page and at home
/// on it, and the slot that places it, in one request.
pub(crate) fn write_note(
    note: NewAnnotation,
    section: &str,
    page: &RevisionReference,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    append(call, page, Some(section), |_, _| {
        Ok(Items::Note(note.clone()))
    })
}

/// The options of `save` that place rows on a page.
pub(crate) fn save_options(step: &SaveStep) -> Option<&'static str> {
    [
        (step.section.is_some(), "section"),
        (step.form.is_some(), "as"),
        (step.live, "live"),
        (step.fixed, "fixed"),
        (step.x.is_some(), "x"),
        (step.y.is_some(), "y"),
        (step.w.is_some(), "w"),
        (step.h.is_some(), "h"),
    ]
    .into_iter()
    .find_map(|(given, option)| given.then_some(option))
}

/// The form a slot showing `target` takes: the one asked for, which the
/// target's kind must have, else none for the kind's default. A form this
/// build cannot render is refused when it is placed, so a page never shows
/// one thing as another.
fn form_of(target: &Reference, asked: Option<&str>) -> Result<Option<SlotForm>, Failure> {
    let (default, others) = SlotForm::of(target);
    let shown = match target {
        Reference::Query { .. } => "a live question".to_owned(),
        other => other.to_string(),
    };
    let asked = asked
        .map(|name| {
            SlotForm::from_name(name)
                .filter(|form| *form == default || others.contains(form))
                .ok_or_else(|| {
                    Failure::bad_value(format!(
                        "--as {name:?}: {shown} shows as {}",
                        std::iter::once(default)
                            .chain(others.iter().copied())
                            .map(SlotForm::as_str)
                            .collect::<Vec<_>>()
                            .join(", ")
                    ))
                })
        })
        .transpose()?;
    let form = asked.unwrap_or(default);
    let rendered = match form {
        SlotForm::Card | SlotForm::Text => true,
        SlotForm::Excerpt => matches!(
            target,
            Reference::Message(_) | Reference::Block { .. } | Reference::Span { .. }
        ),
        SlotForm::Table => matches!(
            target,
            Reference::Query { .. } | Reference::Result { row: None, .. }
        ),
        _ => false,
    };
    if !rendered {
        return Err(not_built(
            &format!(
                "showing {shown} as {}{}",
                form.as_str(),
                if matches!(target, Reference::Query { .. }) {
                    ""
                } else {
                    " (place it with --as card)"
                }
            ),
            "pages.md#forms",
        )
        .into());
    }
    Ok(asked.filter(|form| *form != default))
}

/// `save page:NAME`: one slot per row of the selection, or with `--live`
/// the selection's question as one query slot.
pub(crate) fn save(
    step: &SaveStep,
    selection: &Selection,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    let name = step.name.as_deref().unwrap_or_default();
    let Ok(Reference::Page(page)) = Reference::parse(name) else {
        return Err(Failure::bad_value(format!(
            "{name:?} is not a page reference"
        )));
    };
    if step.watch || step.notify || step.hold.is_some() || step.denominator.is_some() {
        return Err(Failure::bad_request(
            "save page:NAME places rows on a page; --watch, --hold, --notify and --denominator belong to a saved query",
        ));
    }
    let display = || Display {
        fixed: step.fixed,
        x: step.x,
        y: step.y,
        w: step.w,
        h: step.h,
    };
    let question = match (&selection.given, step.live) {
        (super::LineSubject::Query(text), true) => Some(text.clone()),
        (_, true) => {
            return Err(Failure::bad_request(
                "save page:NAME --live places a question: select a query, not rows",
            ));
        }
        (_, false) => None,
    };
    if let Some(question) = question {
        if step.fixed {
            return Err(Failure::bad_request(
                "a live query slot runs at each read; --fixed does not apply to it",
            ));
        }
        let form = form_of(
            &Reference::Query {
                key: String::new(),
                parameters: Vec::new(),
            },
            step.form.as_deref(),
        )?;
        return append(call, &page, step.section.as_deref(), |_, _| {
            Ok(Items::Live(question.clone(), form, display()))
        });
    }
    let rows = match selection.references() {
        Ok(rows) if !rows.is_empty() => rows,
        _ => {
            return Err(Failure::bad_request(
                "save page:NAME places the selection's rows; a selection without archive rows goes on as a question with --live",
            ));
        }
    };
    append(call, &page, step.section.as_deref(), |reader, previous| {
        let previous_slots = previous
            .map(|annotations| {
                let start = annotations
                    .len()
                    .checked_sub(rows.len())
                    .ok_or_else(|| unproved_receipt(call))?;
                Ok::<_, Failure>(&annotations[start..])
            })
            .transpose()?;
        let targets = rows
            .iter()
            .enumerate()
            .map(|(index, row)| {
                let target = match previous_slots {
                    None => target(reader, row, step.fixed)?,
                    Some(slots) => {
                        let old = statement_link(&slots[index], LinkRole::About)
                            .ok_or_else(|| unproved_receipt(call))?;
                        if !placement_target_matches(reader, row, old, step.fixed)? {
                            return Err(unproved_receipt(call));
                        }
                        old.clone()
                    }
                };
                let form = form_of(&target, step.form.as_deref())?;
                Ok((target, form))
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        Ok(Items::Rows(targets, display()))
    })
}

fn placement_target_matches(
    reader: &Reader<'_>,
    selected: &Reference,
    placed: &Reference,
    fixed: bool,
) -> Result<bool, Failure> {
    match (selected, placed) {
        (Reference::Query { .. }, _) => Ok(false),
        (Reference::Annotation(selected), Reference::Annotation(placed)) => {
            if selected.root != placed.root
                || fixed != placed.revision.is_some()
                || (fixed && selected.revision.is_some() && selected != placed)
            {
                return Ok(false);
            }
            let exact = selected
                .revision
                .as_ref()
                .or(placed.revision.as_ref())
                .unwrap_or(&placed.root);
            let reference = RevisionReference::exact(placed.root.clone(), exact.clone());
            Ok(reader
                .annotation(&reference)?
                .is_some_and(|ann| ann.fact.kind != AnnotationKind::Slot))
        }
        (Reference::Page(selected), Reference::Page(placed)) if selected != placed => {
            recorded_target(reader, selected, placed)
        }
        _ => Ok(selected == placed),
    }
}

/// What a slot placed for `row` shows. An annotation is held by its family,
/// so the slot follows its revisions, or by its exact revision when fixed; a
/// page is held by its root, so renaming it breaks nothing; a page name no
/// page has stays as written and attaches when the page is made.
fn target(reader: &Reader<'_>, row: &Reference, fixed: bool) -> Result<Reference, Failure> {
    Ok(match row {
        Reference::Query { .. } => {
            return Err(Failure::bad_request(format!(
                "{row} goes on a page as a question: select it alone, with --live"
            )));
        }
        Reference::Annotation(revision) => {
            let found = reader
                .annotation(revision)?
                .ok_or_else(|| Failure::not_found(format!("no annotation {revision}")))?;
            if found.fact.kind == polylogue_model::annotation::AnnotationKind::Slot {
                return Err(not_built(
                    "moving a slot with save page:NAME (withdraw it and place it again)",
                    "pages.md#writing",
                )
                .into());
            }
            Reference::Annotation(if fixed {
                RevisionReference::exact(found.fact.root, found.fact.id)
            } else {
                RevisionReference {
                    root: found.fact.root,
                    revision: None,
                }
            })
        }
        other => stored_references(std::slice::from_ref(other), reader)?.remove(0),
    })
}

/// `edit [TITLE] [--key NAME]` on a page: one revision of its record with
/// the new title, the new name, or both. Stored references hold the page's
/// root, so a rename breaks none of them.
pub(crate) fn edit(
    step: &EditStep,
    page: &RevisionReference,
    reader: &Reader<'_>,
    bases: Option<&[RevisionReference]>,
) -> Result<UserWrite, Failure> {
    if step.text.is_none() && step.key.is_none() {
        return Err(Failure::bad_request(
            "edit on a page takes its new title, --key NAME to rename it, or both",
        ));
    }
    if let Some(name) = &step.key
        && !valid_page_name(name)
    {
        return Err(Failure::bad_value(format!(
            "--key {name:?} is not a page name: use lowercase words joined by `-`, grouped by `/`"
        )));
    }
    let current = match bases {
        Some([base]) if page.revision.is_none() && base.revision.is_some() => {
            let missing =
                || Failure::conflict("the recorded edit base does not identify this page");
            let annotation = reader.annotation(base)?.ok_or_else(missing)?;
            if !recorded_name(reader, &page.root, &annotation)? {
                return Err(missing());
            }
            annotation
        }
        Some(_) => {
            return Err(Failure::conflict(
                "the recorded edit has no exact page base",
            ));
        }
        None => stored(reader, page)?
            .and_then(|found| found.current)
            .ok_or_else(|| Failure::not_found(format!("no page {}", printed(page))))?,
    };
    if let Some(name) = &step.key
        && bases.is_none()
    {
        let named = RevisionReference {
            root: name.clone(),
            revision: None,
        };
        // A name a page carried before a rename is free; a current page's
        // is not.
        if reader.page(&named)?.is_some_and(|other| {
            other.root != current.fact.root
                && other.current.is_some()
                && other.earlier_name.is_none()
        }) {
            return Err(Failure::conflict(format!(
                "page:{name} is another page; a page is renamed to a name no page has"
            )));
        }
    }
    let value = match &step.text {
        None => Change::Keep,
        Some(title) => {
            let mut value = current.fact.value.clone().unwrap_or_default();
            value["title"] = serde_json::Value::String(title.clone());
            Change::Set(value)
        }
    };
    Ok(UserWrite::ReviseAnnotations {
        bases: vec![RevisionReference::exact(current.fact.root, current.fact.id)],
        patch: AnnotationPatch {
            key: step.key.clone().map_or(Change::Keep, Change::Set),
            value,
            ..AnnotationPatch::default()
        },
        patches: Vec::new(),
    })
}

/// `edit` of a page with its working copy as the text: each block whose
/// text differs from the exact revision it was read at is revised with its
/// own text, in one request with one undo line. A block whose base is no
/// longer current is refused alone; generated regions are not checked in.
/// The comparison is with the bases the file names, so a retried request
/// prepares the same write.
pub(crate) fn check_in(
    text: &str,
    page: &RevisionReference,
    reader: &Reader<'_>,
) -> Result<UserWrite, Failure> {
    use polylogue_model::markdown::{BlockBody, parse_working_copy};
    let copy = parse_working_copy(text).map_err(|error| Failure::bad_value(error.to_string()))?;
    let found = stored(reader, page)?
        .ok_or_else(|| Failure::not_found(format!("no page {}", printed(page))))?;
    let exact = |written: &str, what: &str| -> Result<RevisionReference, Failure> {
        match Reference::parse(written) {
            Ok(Reference::Annotation(revision) | Reference::Page(revision))
                if revision.revision.is_some() =>
            {
                Ok(revision)
            }
            _ => {
                let (root, revision) = written.split_once('@').ok_or_else(|| {
                    Failure::bad_value(format!("{what} {written:?} names no exact revision"))
                })?;
                Ok(RevisionReference::exact(
                    root.to_owned(),
                    revision.to_owned(),
                ))
            }
        }
    };
    let base_fact = |base: &RevisionReference| -> Result<_, Failure> {
        Ok(reader
            .annotation(base)?
            .ok_or_else(|| {
                Failure::not_found(format!(
                    "annotation:{}@{} is not stored",
                    base.root,
                    base.revision.as_deref().unwrap_or_default()
                ))
            })?
            .fact)
    };
    let record = exact(&copy.record, "the header's record")?;
    if record.root != found.root {
        return Err(Failure::conflict(format!(
            "the working copy is of {}, not {}",
            copy.record,
            printed(page)
        )));
    }
    let mut bases = Vec::new();
    let mut patches = Vec::new();
    let mut set = |base: RevisionReference, value: serde_json::Value| {
        bases.push(base);
        patches.push(AnnotationPatch {
            value: Change::Set(value),
            ..AnnotationPatch::default()
        });
    };
    let record_fact = base_fact(&record)?;
    let mut record_value = record_fact.value.clone().unwrap_or_default();
    if record_value["title"].as_str() != Some(copy.title.as_str()) {
        record_value["title"] = serde_json::Value::String(copy.title.clone());
        set(record, record_value);
    }
    let mut new = 0;
    for block in &copy.blocks {
        match (&block.slot, &block.body) {
            (_, BlockBody::New { .. }) => new += 1,
            (_, BlockBody::Generated { .. }) => {}
            (
                _,
                BlockBody::Text {
                    annotation, text, ..
                },
            ) => {
                let base = exact(annotation, "a text slot's annotation")?;
                let fact = base_fact(&base)?;
                let before = fact
                    .text()
                    .map(str::to_owned)
                    .or_else(|| fact.value.as_ref().map(ToString::to_string))
                    .unwrap_or_default();
                if before.trim_end() != text.trim_end() {
                    set(base, super::annotate::edited_value(&fact, text)?);
                }
            }
            (Some(slot), BlockBody::Heading { level, text }) => {
                let base = exact(slot, "a heading slot")?;
                let fact = base_fact(&base)?;
                let mut value = fact.value.clone().unwrap_or_default();
                let heading = &value["heading"];
                if heading["text"].as_str() != Some(text.as_str())
                    || heading["level"].as_u64() != Some(u64::from(*level))
                {
                    value["heading"]["text"] = serde_json::Value::String(text.clone());
                    value["heading"]["level"] = serde_json::json!(level);
                    set(base, value);
                }
            }
            (None, BlockBody::Heading { .. }) => new += 1,
        }
    }
    if new > 0 {
        return Err(not_built(
            "new blocks in a working copy; write them with `note TEXT --section HEADING`",
            "page-working-copy.md#check-in",
        )
        .into());
    }
    if bases.is_empty() {
        return Err(Failure::bad_request(
            "the working copy is unchanged; nothing to check in",
        ));
    }
    Ok(UserWrite::ReviseAnnotations {
        bases,
        patch: AnnotationPatch::default(),
        patches,
    })
}

/// Match either a literal reference or a Page name witnessed by the exact
/// written revision (or initial revision for a root target). Current name
/// reuse cannot make a different root match.
fn recorded_target(
    reader: &Reader<'_>,
    selected: &RevisionReference,
    target: &RevisionReference,
) -> Result<bool, Failure> {
    if selected.revision != target.revision {
        return Ok(false);
    }
    let exact = RevisionReference::exact(
        target.root.clone(),
        target
            .revision
            .clone()
            .unwrap_or_else(|| target.root.clone()),
    );
    match reader.annotation(&exact)? {
        Some(annotation) => recorded_name(reader, &selected.root, &annotation),
        None => Ok(false),
    }
}

pub(super) fn recorded_references_match(
    reader: &Reader<'_>,
    selected: &[Reference],
    targets: &[Reference],
) -> Result<bool, Failure> {
    match_recorded_references(reader, selected, targets, false)
}

pub(super) fn withdrawal_matches(
    reader: &Reader<'_>,
    selected: &[Reference],
    targets: &[Reference],
) -> Result<bool, Failure> {
    match_recorded_references(reader, selected, targets, true)
}

fn match_recorded_references(
    reader: &Reader<'_>,
    selected: &[Reference],
    targets: &[Reference],
    withdrawal: bool,
) -> Result<bool, Failure> {
    if selected.len() != targets.len() {
        return Ok(false);
    }
    for (selected, target) in selected.iter().zip(targets) {
        let matches = match (selected, target) {
            (Reference::Page(page), Reference::Page(target)) if !withdrawal && page != target => {
                recorded_target(reader, page, target)?
            }
            (Reference::Page(page), Reference::Annotation(target)) if withdrawal => {
                recorded_target(reader, page, target)?
            }
            _ => selected == target,
        };
        if !matches {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The rows a withdrawal names, with each page as its record: the family
/// for a page, one revision for `page:ROOT@REVISION`.
pub(crate) fn withdrawn(
    references: Vec<Reference>,
    reader: &Reader<'_>,
) -> Result<Vec<Reference>, Failure> {
    references
        .into_iter()
        .map(|reference| match reference {
            Reference::Page(page) => {
                let found = reader
                    .page(&page)?
                    .ok_or_else(|| Failure::not_found(format!("no page {}", printed(&page))))?;
                Ok(Reference::Annotation(RevisionReference {
                    root: found.root,
                    revision: page.revision,
                }))
            }
            other => Ok(other),
        })
        .collect()
}
