//! Page work done by the line's ordinary verbs on a `page:` selection:
//! `note` writes the page record, a heading or a note placed in a section,
//! `save page:NAME` places rows, `edit` retitles and renames, `withdraw`
//! takes the page back and `read` renders it. A page is annotations only, so
//! each of these is an ordinary authored request (docs/pages.md).
mod read;

use super::annotate::wrote;
use super::{Selection, StepDone};
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use crate::protocol::not_built;
use crate::protocol::steps::{EditStep, NoteStep, SaveStep};
use polylogue_model::annotation::values::{
    self, Brief, Heading, Layout, Page, Slot, SlotForm, SlotMode, valid_page_name,
};
use polylogue_model::annotation::{
    AnnotationPatch, Change, LinkRole, NewAnnotation, NewAnnotationLink,
};
use polylogue_model::page::{
    OrderKey, PlacedSlot, headings_titled, order_suffix, page_reference, page_statement,
    position_at_end, slot_reference, slot_statement, write_id,
};
use polylogue_model::user::UserWrite;
use polylogue_model::{Reference, RevisionReference};
use polylogue_store::{Reader, StoreError, annotations::StoredPage};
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

/// A page write is computed from the page as it stands (the heading a
/// section names, the last position under it), so a retried step submits the
/// write its first run accepted instead of computing another.
fn submit(
    call: &Call<'_>,
    statements: impl FnOnce(&Reader<'_>) -> Result<Vec<NewAnnotation>, Failure>,
) -> Result<StepDone, Failure> {
    let reader = call.reader()?;
    let scope = reader.scope_token();
    let write = match reader.user_request(call.request_id)? {
        Some(previous)
            if previous.machine == call.invocation.machine
                && previous.authorship == call.invocation.authorship
                && matches!(previous.write, UserWrite::Assert { .. }) =>
        {
            previous.write
        }
        Some(_) => return Err(StoreError::Conflict(call.request_id.into()).into()),
        None => UserWrite::Assert {
            annotations: statements(&reader)?,
        },
    };
    drop(reader);
    wrote(write, call, Some(scope))
}

/// `note TITLE --as page` on `page:NAME`: the page record. It revises the
/// current page of that name, and otherwise makes the page.
pub(crate) fn write_record(
    step: &NoteStep,
    page: &RevisionReference,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    let statement = record_statement(step, page, &call.reader()?)?;
    wrote(
        UserWrite::Assert {
            annotations: vec![statement],
        },
        call,
        None,
    )
}

fn record_statement(
    step: &NoteStep,
    page: &RevisionReference,
    reader: &Reader<'_>,
) -> Result<NewAnnotation, Failure> {
    let NoteStep {
        text,
        kind: _,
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
    let current = match named_page(reader, page)? {
        Some(found) if found.current.is_none() && found.root == page.root => {
            return Err(withdrawn_page(&found));
        }
        Some(found) if found.earlier_name.is_none() => found.current,
        _ => None,
    };
    let fresh = || Page {
        title: text.clone(),
        layout: layout.unwrap_or(Layout::Linear),
        template: None,
        params: None,
        brief: brief.unwrap_or(Brief::Contents),
    };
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
    for text in scope {
        statement.links.push(NewAnnotationLink {
            role: LinkRole::Scope,
            reference: Reference::parse(text).map_err(Failure::bad_value)?,
        });
    }
    Ok(statement)
}

/// Where one request's slots go: the page (made by this request when no
/// page has the name), the heading they sit under (made when no heading has
/// the section's title) and the positions after what is already there.
struct Place {
    request: String,
    /// How many statements the request writes; a statement's ID follows
    /// from it.
    total: usize,
    /// The page record and the section heading this request makes, which
    /// are written before its own statements.
    made: Vec<NewAnnotation>,
    page: String,
    parent: Option<String>,
    slots: Vec<PlacedSlot>,
    last: Option<OrderKey>,
}

impl Place {
    /// The place for `own` statements on `page`, under the heading titled
    /// `section` when one is named.
    fn new(
        reader: &Reader<'_>,
        call: &Call<'_>,
        page: &RevisionReference,
        section: Option<&str>,
        own: usize,
    ) -> Result<Self, Failure> {
        let found = stored(reader, page)?;
        let slots = match &found {
            // A slot this build cannot read is no heading and holds no
            // position a new slot must follow.
            Some(found) => reader
                .page_slots(&found.root)?
                .into_iter()
                .filter_map(|slot| PlacedSlot::new(slot).ok())
                .collect(),
            None => Vec::new(),
        };
        let heading = match section {
            None => None,
            Some(title) if title.trim().is_empty() => {
                return Err(Failure::bad_value("--section needs a heading's title"));
            }
            Some(title) => Some(match headings_titled(&slots, title).as_slice() {
                [] => None,
                [heading] => Some(heading.root().to_owned()),
                headings => {
                    return Err(StoreError::Ambiguous {
                        reference: format!("section {title:?} of {}", printed(page)),
                        candidates: headings
                            .iter()
                            .map(|heading| heading.reference().to_string())
                            .collect(),
                    }
                    .into());
                }
            }),
        };
        let makes_page = found.is_none();
        let makes_heading = matches!(heading, Some(None));
        let mut place = Self {
            request: call.request_id.into(),
            total: usize::from(makes_page) + usize::from(makes_heading) + own,
            made: Vec::new(),
            page: String::new(),
            parent: None,
            slots,
            last: None,
        };
        place.page = match found {
            Some(found) => found.root,
            // A page that does not exist is made with its name as its title.
            None => {
                let name = new_name(page)?;
                place.made.push(page_statement(
                    name,
                    &Page {
                        title: name.into(),
                        layout: Layout::Linear,
                        template: None,
                        params: None,
                        brief: Brief::Contents,
                    },
                ));
                place.id(1)
            }
        };
        place.parent = match heading {
            None => None,
            Some(Some(root)) => Some(root),
            // A title no heading has makes the section at the end of the page.
            Some(None) => {
                let statement = place.slot(
                    None,
                    Shown {
                        heading: Some(Heading {
                            text: section.unwrap_or_default().into(),
                            level: 2,
                        }),
                        ..Shown::default()
                    },
                );
                place.made.push(statement);
                place.last = None;
                Some(place.id(place.made.len()))
            }
        };
        Ok(place)
    }

    /// The ID the request's `n`-th statement takes.
    fn id(&self, n: usize) -> String {
        write_id(&self.request, n, self.total)
    }

    /// The ID of the request's `n`-th own statement, after those it makes.
    fn own_id(&self, n: usize) -> String {
        self.id(self.made.len() + n)
    }

    /// A slot after every slot under the place's heading.
    fn slot(&mut self, about: Option<Reference>, shown: Shown) -> NewAnnotation {
        let position = position_at_end(
            &self.slots,
            self.parent.as_deref(),
            self.last.as_ref(),
            order_suffix(&self.request),
        );
        self.last = Some(position.clone());
        let number = |value: Option<i64>| value.map(serde_json::Number::from);
        slot_statement(
            &self.page,
            &Slot {
                parent: self.parent.as_deref().map(slot_reference),
                position,
                mode: shown.mode.unwrap_or(SlotMode::Current),
                form: shown.form,
                heading: shown.heading,
                query: shown.query,
                caption: None,
                x: number(shown.x),
                y: number(shown.y),
                w: number(shown.w),
                h: number(shown.h),
            },
            about,
        )
    }

    fn statements(self, own: Vec<NewAnnotation>) -> Vec<NewAnnotation> {
        debug_assert_eq!(self.made.len() + own.len(), self.total);
        self.made.into_iter().chain(own).collect()
    }
}

/// What a new slot holds besides its `about` link, and how it shows it.
#[derive(Default)]
struct Shown {
    mode: Option<SlotMode>,
    form: Option<SlotForm>,
    heading: Option<Heading>,
    query: Option<String>,
    x: Option<i64>,
    y: Option<i64>,
    w: Option<i64>,
    h: Option<i64>,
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
    submit(call, |reader| {
        let mut place = Place::new(reader, call, page, step.section.as_deref(), 1)?;
        let heading = place.slot(
            None,
            Shown {
                heading: Some(Heading {
                    text: step.text.clone(),
                    level,
                }),
                ..Shown::default()
            },
        );
        Ok(place.statements(vec![heading]))
    })
}

/// `note TEXT --section S` on a page: the note, about the page and at home
/// on it, and the slot that places it, in one request.
pub(crate) fn write_note(
    mut note: NewAnnotation,
    section: &str,
    page: &RevisionReference,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    submit(call, |reader| {
        let mut place = Place::new(reader, call, page, Some(section), 2)?;
        let home = page_reference(&place.page);
        for role in [LinkRole::About, LinkRole::Scope] {
            note.links.push(NewAnnotationLink {
                role,
                reference: home.clone(),
            });
        }
        let slot = place.slot(Some(slot_reference(&place.own_id(1))), Shown::default());
        Ok(place.statements(vec![note, slot]))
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
    let shown = |form| Shown {
        mode: step.fixed.then_some(SlotMode::Fixed),
        form,
        x: step.x,
        y: step.y,
        w: step.w,
        h: step.h,
        ..Shown::default()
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
        return submit(call, |reader| {
            let mut place = Place::new(reader, call, &page, step.section.as_deref(), 1)?;
            let slot = place.slot(
                None,
                Shown {
                    query: Some(question),
                    ..shown(form)
                },
            );
            Ok(place.statements(vec![slot]))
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
    submit(call, |reader| {
        let targets = rows
            .iter()
            .map(|row| {
                let target = target(reader, row, step.fixed)?;
                Ok((form_of(&target, step.form.as_deref())?, target))
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        let mut place = Place::new(reader, call, &page, step.section.as_deref(), targets.len())?;
        let slots = targets
            .into_iter()
            .map(|(form, target)| place.slot(Some(target), shown(form)))
            .collect();
        Ok(place.statements(slots))
    })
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
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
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
    let reader = call.reader()?;
    let current = stored(&reader, page)?
        .and_then(|found| found.current)
        .ok_or_else(|| Failure::not_found(format!("no page {}", printed(page))))?;
    if let Some(name) = &step.key {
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
    drop(reader);
    let value = match &step.text {
        None => Change::Keep,
        Some(title) => {
            let mut value = current.fact.value.clone().unwrap_or_default();
            value["title"] = serde_json::Value::String(title.clone());
            Change::Set(value)
        }
    };
    wrote(
        UserWrite::ReviseAnnotations {
            bases: vec![RevisionReference::exact(current.fact.root, current.fact.id)],
            patch: AnnotationPatch {
                key: step.key.clone().map_or(Change::Keep, Change::Set),
                value,
                ..AnnotationPatch::default()
            },
        },
        call,
        None,
    )
}

/// The rows a withdrawal names, with each page as its record: the family
/// for a page, one revision for `page:ROOT@REVISION`.
pub(crate) fn withdrawn(
    references: Vec<Reference>,
    call: &Call<'_>,
) -> Result<Vec<Reference>, Failure> {
    if !references
        .iter()
        .any(|reference| matches!(reference, Reference::Page(_)))
    {
        return Ok(references);
    }
    let reader = call.reader()?;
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
