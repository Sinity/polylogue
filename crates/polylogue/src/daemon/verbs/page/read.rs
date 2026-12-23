//! Read an authored page in layout order, resolving only the slots the pager visits.
mod preview;
use super::printed;
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use crate::daemon::verbs::StepDone;
use crate::protocol::ProductCode as _;

use crate::protocol::not_built;
use crate::protocol::steps::ReadStep;
use polylogue_model::annotation::values::{self, SlotForm, SlotMode};
use polylogue_model::annotation::{Annotation, AnnotationLink, LinkRole, TargetState};
use polylogue_model::page::{PlacedSlot, SlotBody, reading_order};
use polylogue_model::read::{
    AcceptedText, AnnotationAt, Card, Citation, Figure, HeaderKind, ItemKind, PageReview,
    ReadHeader, ReadItem, ReadOptions, SelectionKey, SlotContent, SlotItem, Source, TimeValue,
    ValueState, View,
};
use polylogue_model::{BlobHash, Code, Reference, RevisionReference, WrittenBy};
use polylogue_reading::operation::Context;

use polylogue_store::Reader;
use polylogue_store::read::limit::ReadLimit;

use std::ops::ControlFlow;
use std::sync::Arc;

fn figure(name: &str, value: impl Into<serde_json::Value>) -> Figure {
    Figure {
        name: name.into(),
        value: ValueState::known(value.into()),
        unit: None,
    }
}

fn check(step: &ReadStep) -> Result<(), Failure> {
    match step.options.view {
        View::Transcript | View::Contents => {}
        View::Changes => {
            return Err(not_built(
                "read --view changes of a page",
                "pages.md#time-and-checkpoints",
            )
            .into());
        }
        view => {
            return Err(Failure::bad_request(format!(
                "a page has no {view} view; read it without --view"
            )));
        }
    }
    let plain = ReadOptions {
        view: step.options.view,
        at: step.options.at.clone(),
        ..ReadOptions::default()
    };
    if step.options != plain || step.delivery.streams() {
        return Err(not_built(
            "ranges, show and hide words, and streams of a page read",
            "pages.md#reading",
        )
        .into());
    }
    Ok(())
}

pub(crate) fn read(
    step: ReadStep,
    reference: &RevisionReference,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    check(&step)?;
    let mut request = crate::daemon::verbs::read::request_for(step, printed(reference))?;
    let context = call.context()?;
    let deadline = context
        .invocation()
        .accepted_request()
        .map_or(Default::default(), |r| r.deadline);
    match render(&mut request, reference, call, &context, deadline) {
        Err(mut failure) if failure.is(Code::StaleCursor) => {
            // Restart just this read. Earlier steps may have changed the Page.
            let restart =
                crate::daemon::verbs::read::ready_read(&request, None, &context, deadline)?;
            failure.error = failure
                .error
                .with_suggestion(command_surface::Suggestion::Request(restart.request));
            Err(failure)
        }
        result => result,
    }
}

fn render(
    request: &mut polylogue_reading::ReadRequest,
    reference: &RevisionReference,
    call: &Call<'_>,
    context: &Context,
    deadline: command_surface::Deadline,
) -> Result<StepDone, Failure> {
    let reader = call.reader()?;
    // A page read at a past position shows the page, its slots and the
    // revisions they showed as they stood then.
    let as_of = polylogue_reading::authored_at(&reader, request, context)?;
    let page = reader.page_at(reference, as_of)?.ok_or_else(|| {
        Failure::not_found(match &request.options.at {
            Some(at) => format!("no page {} at {at}", printed(reference)),
            None => format!(
                "no page {0}; make it with `polylogue {0} note 'TITLE' --as page`",
                printed(reference)
            ),
        })
    })?;
    // A record or a slot stored in a shape this build does not read is
    // shown with the reason, as far as it can be read; the rest of the page
    // reads as it is.
    let record = page.record.fact.value.clone().unwrap_or_default();
    let field = |name: &str| record[name].as_str().unwrap_or("unknown").to_owned();
    let mut unreadable = Vec::new();
    let slots = reading_order(
        reader
            .page_slots_at(&page.root, as_of)?
            .into_iter()
            .filter_map(|slot| match PlacedSlot::new(slot.clone()) {
                Ok(placed) => Some(placed),
                Err(error) => {
                    unreadable.push((slot, error.to_string()));
                    None
                }
            })
            .collect(),
    );
    let shown = RevisionReference::exact(page.root.clone(), page.record.fact.id.clone());
    let mut figures = vec![
        figure("name", page.record.fact.key.clone().unwrap_or_default()),
        figure("record", printed(&shown)),
        figure("layout", field("layout")),
        figure("brief", field("brief")),
        figure("slots", slots.len() + unreadable.len()),
    ];
    if let Some(at) = &request.options.at {
        figures.push(figure("at", at.to_string()));
    }
    if let Err(error) = page.record.fact.validate() {
        figures.push(figure(
            "unreadable",
            format!("the stored page record cannot be read: {error}"),
        ));
    }
    let mut notes = Vec::new();
    match &page.current {
        None if !page.competing.is_empty() => figures.push(figure(
            "state",
            format!(
                "one of competing current revisions of the page record: {}",
                page.competing
                    .iter()
                    .map(|id| printed(&RevisionReference::exact(page.root.clone(), id.clone())))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )),
        None => figures.push(figure("state", "withdrawn")),
        Some(current) if current.fact.id != page.record.fact.id => {
            figures.push(figure(
                "state",
                format!(
                    "an earlier revision of the page record; the current one is {}",
                    printed(&RevisionReference::exact(
                        page.root.clone(),
                        current.fact.id.clone()
                    ))
                ),
            ));
        }
        Some(_) => {}
    }
    if let Some(earlier) = &page.earlier_name {
        let renamed = format!("page:{earlier} was renamed to page:{}", page.name());
        figures.push(figure("renamed", renamed.clone()));
        notes.push(renamed);
    }
    let target = if reference.revision.is_some() {
        printed(&shown)
    } else {
        format!("page:{}", page.name())
    };
    request.target.clone_from(&target);
    let header = ReadHeader {
        target: target.clone(),
        view: request.options.view,
        title: match record["title"].as_str() {
            Some(title) => ValueState::known(title.to_owned()),
            None => ValueState::Unavailable {
                reason: "the stored page record has no title".into(),
            },
        },
        kind: HeaderKind::Record {
            record_type: "page".into(),
        },
        figures,
        zone: Some(context.clock.day.zone_name().to_owned()),
        snapshot: None,
        options: None,
    };
    let listing = super::super::presentation::Listing {
        header,
        notes,
        count: slots.len() + unreadable.len(),
        selection: SelectionKey::address(&Reference::Page(shown.clone()))
            .map_err(Failure::internal)?,
        address: printed(&shown),
    };
    let contents = request.options.view == View::Contents;
    super::super::presentation::render(
        request,
        &reader,
        context,
        deadline,
        listing,
        |index, evaluation| {
            if let Some(slot) = slots.get(index) {
                item(&reader, evaluation, call.limit, slot, as_of, contents)
            } else {
                let (slot, error) = &unreadable[index - slots.len()];
                Ok(unreadable_item(slot, error))
            }
        },
    )
}

fn unreadable_item(slot: &Annotation, error: &str) -> ReadItem {
    // Where an unreadable slot sits is part of what cannot be read.
    let own = polylogue_model::page::slot_reference(&slot.fact.root).to_string();
    ReadItem {
        source: Source::record(own.clone()),
        kind: ItemKind::Slot {
            slot: Box::new(SlotItem {
                slot: own,
                revision: Some(format!("{}@{}", slot.fact.root, slot.fact.id)),
                parent: None,
                position: slot
                    .fact
                    .value
                    .as_ref()
                    .and_then(|value| value["position"].as_str())
                    .unwrap_or_default()
                    .to_owned(),
                mode: SlotMode::Current,
                form: None,
                caption: None,
                x: None,
                y: None,
                w: None,
                h: None,
                author: slot.fact.author.clone(),
                shows: SlotContent::Absent {
                    state: TargetState::Missing,
                    reason: Some(format!("the stored slot cannot be read: {error}")),
                },
            }),
        },
    }
}

fn item(
    reader: &Reader<'_>,
    context: &Arc<Context>,
    limit: &ReadLimit,
    slot: &PlacedSlot,
    as_of: Option<AnnotationAt>,
    contents: bool,
) -> Result<ReadItem, Failure> {
    let fact = &slot.annotation.fact;
    let value = &slot.slot;
    // The slot by its family: withdrawing that takes the slot off the page
    // whatever revisions moved it.
    let own = slot.reference().to_string();
    let body = slot.body();
    let source = body
        .as_ref()
        .ok()
        .and_then(|body| body.target())
        .map_or_else(|| own.clone(), ToString::to_string);
    let shown = match body {
        Ok(body) if contents => summary(reader, slot, body, as_of),
        Ok(body) => shows(reader, context, limit, slot, body, as_of),
        Err(error) => Ok(SlotContent::Unsupported {
            reason: error.to_string(),
        }),
    };
    Ok(ReadItem {
        source: Source::record(source),
        kind: ItemKind::Slot {
            slot: Box::new(SlotItem {
                slot: own,
                revision: Some(format!("{}@{}", fact.root, fact.id)),
                parent: value.parent.as_ref().map(ToString::to_string),
                position: value.position.to_string(),
                mode: value.mode,
                form: value.form,
                caption: value.caption.clone(),
                x: value.x.clone(),
                y: value.y.clone(),
                w: value.w.clone(),
                h: value.h.clone(),
                author: fact.author.clone(),
                shows: match shown {
                    Ok(shows) => shows,
                    Err(failure) if ends_the_read(&failure) => return Err(failure),
                    // One slot whose target cannot be read leaves the rest
                    // of the page readable, and names why it is not shown.
                    Err(failure) => SlotContent::Absent {
                        state: TargetState::Missing,
                        reason: Some(failure.error.message),
                    },
                },
            }),
        },
    })
}

/// The read's own deadline, its cancellation, the daemon stopping and a
/// fault of the daemon end the page; any other failure is one slot's.
fn ends_the_read(failure: &Failure) -> bool {
    [
        Code::DeadlineExceeded,
        Code::Cancelled,
        Code::ShuttingDown,
        Code::Internal,
    ]
    .iter()
    .any(|code| failure.is(*code))
}

/// Contents never runs a question or loads a saved table.
fn summary(
    reader: &Reader<'_>,
    slot: &PlacedSlot,
    body: SlotBody<'_>,
    as_of: Option<AnnotationAt>,
) -> Result<SlotContent, Failure> {
    let mut figures = Vec::new();
    let title = match body {
        SlotBody::Heading(h) => {
            return Ok(SlotContent::Heading {
                text: h.text.clone(),
                level: h.level,
            });
        }
        SlotBody::Live(query) => format!("query {}", query.lines().next().unwrap_or_default()),
        SlotBody::Empty => {
            return Ok(SlotContent::Absent {
                state: TargetState::Missing,
                reason: Some("empty slot".into()),
            });
        }
        SlotBody::Referent(Reference::Annotation(revision)) => {
            match annotation(reader, revision, false, as_of)? {
                SlotContent::Text {
                    annotation,
                    annotation_kind,
                    author,
                    text,
                    citations,
                    review,
                    ..
                } => {
                    if let Some(state) = review {
                        figures.push(figure("review", state.label()));
                    }
                    figures.push(figure("read", format!("polylogue {annotation} read")));
                    figures.push(figure("citations", citations.len()));
                    figures.push(figure(
                        "changed",
                        citations
                            .iter()
                            .filter(|c| c.state == TargetState::Changed)
                            .count(),
                    ));
                    format!(
                        "{annotation_kind} by {author} · {}",
                        if review == Some(PageReview::Rejected) {
                            "rejected"
                        } else {
                            text.lines().next().unwrap_or_default()
                        }
                    )
                }
                other => return Ok(other),
            }
        }
        SlotBody::Kept(target) | SlotBody::Referent(target) => {
            figures.push(figure("read", format!("polylogue {target} read")));
            slot.slot
                .caption
                .clone()
                .unwrap_or_else(|| target.to_string())
        }
    };
    Ok(SlotContent::Card {
        card: Box::new(Card::Fields { title, figures }),
    })
}

/// What the slot shows now.
fn shows(
    reader: &Reader<'_>,
    context: &Arc<Context>,
    limit: &ReadLimit,
    slot: &PlacedSlot,
    body: SlotBody<'_>,
    as_of: Option<AnnotationAt>,
) -> Result<SlotContent, Failure> {
    let target = match body {
        SlotBody::Heading(heading) => {
            return Ok(SlotContent::Heading {
                text: heading.text.clone(),
                level: heading.level,
            });
        }
        SlotBody::Live(query) => return preview::live(reader, context, limit, query),
        SlotBody::Kept(result) => return preview::saved(reader, context, limit, result),
        SlotBody::Referent(target) => target,
        SlotBody::Empty => {
            return Ok(SlotContent::Absent {
                state: TargetState::Missing,
                reason: None,
            });
        }
    };
    let card = slot.slot.form == Some(SlotForm::Card);
    match target {
        Reference::Annotation(revision) => annotation(reader, revision, card, as_of),
        Reference::Message(_) | Reference::Block { .. } | Reference::Span { .. } if !card => {
            excerpt(reader, &slot.annotation, target)
        }
        Reference::Session(id) => Ok(match reader.session(id)? {
            Some(session) => SlotContent::Card {
                card: Box::new(Card::Session {
                    session: Box::new(session),
                    annotations: Vec::new(),
                    lineage_complete: ValueState::NotApplicable,
                    open: None,
                }),
            },
            None => SlotContent::Absent {
                state: TargetState::Waiting,
                reason: None,
            },
        }),
        // A name no page carries is a wanted page: the slot waits for it.
        Reference::Page(page) => Ok(match reader.page_at(page, as_of)? {
            Some(found) => {
                let title = match found.record.fact.validate() {
                    Ok(values::Value::Page(record)) => record.title,
                    _ => found.name().to_owned(),
                };
                let mut figures = vec![
                    figure("page", format!("page:{}", found.name())),
                    figure("slots", reader.page_slots_at(&found.root, as_of)?.len()),
                ];
                if found.current.is_none() && found.competing.is_empty() {
                    figures.push(figure("state", "withdrawn"));
                }
                SlotContent::Card {
                    card: Box::new(Card::Fields { title, figures }),
                }
            }
            None => SlotContent::Absent {
                state: TargetState::Waiting,
                reason: None,
            },
        }),
        other => Ok(SlotContent::Card {
            card: Box::new(Card::Fields {
                title: other.to_string(),
                figures: Vec::new(),
            }),
        }),
    }
}

fn review(
    reader: &Reader<'_>,
    fact: &polylogue_model::annotation::AnnotationFact,
    as_of: Option<AnnotationAt>,
) -> Result<Option<PageReview>, Failure> {
    use polylogue_model::{Author, annotation::AnnotationKind};
    if fact.author == Author::Operator {
        return Ok(None);
    }
    let mut state = None;
    let flow = reader.visit_annotation_references_linked_at(
        &fact.reference(),
        &[LinkRole::About],
        as_of,
        |revision| {
            if let Some(found) = reader.annotation_at(&revision, as_of)?
                && found.fact.kind == AnnotationKind::Judgment
                && found.fact.author == Author::Operator
            {
                let decision = match found.fact.key.as_deref() {
                    Some("accepted") => PageReview::Accepted,
                    Some("rejected") => PageReview::Rejected,
                    Some("deferred") => PageReview::Deferred,
                    _ => return Ok(ControlFlow::Continue(())),
                };
                state = Some(if state.is_some_and(|other| other != decision) {
                    PageReview::Conflict
                } else {
                    decision
                });
            }
            Ok(ControlFlow::Continue(()))
        },
    )?;
    debug_assert!(flow.is_continue());
    Ok(Some(state.unwrap_or(PageReview::Proposed)))
}

fn citations(
    reader: &Reader<'_>,
    fact: &polylogue_model::annotation::AnnotationFact,
    as_of: Option<AnnotationAt>,
) -> Result<Vec<Citation>, Failure> {
    fact.links
        .iter()
        .filter(|link| link.role == LinkRole::Cites)
        .map(|link| citation(reader, link, as_of))
        .collect()
}

/// A merge with distinct accepted ancestors has no single baseline.
fn accepted_text(
    reader: &Reader<'_>,
    fact: &polylogue_model::annotation::AnnotationFact,
    as_of: Option<AnnotationAt>,
) -> Result<Option<Box<AcceptedText>>, Failure> {
    let mut seen = std::collections::BTreeSet::new();
    let mut pending = vec![fact.clone()];
    let mut baseline = None;
    while let Some(current) = pending.pop() {
        for link in current
            .links
            .into_iter()
            .filter(|link| link.role == LinkRole::Revises)
        {
            let Reference::Annotation(base) = link.reference else {
                continue;
            };
            if base.revision.is_none() || base.root != fact.root || !seen.insert(base.to_string()) {
                continue;
            }
            let Some(earlier) = reader.annotation_at(&base, as_of)? else {
                continue;
            };
            let prior = earlier.fact;
            if matches!(
                review(reader, &prior, as_of)?,
                None | Some(PageReview::Accepted)
            ) {
                if baseline.is_some() {
                    return Ok(None);
                }
                if let Some(text) = prior.text() {
                    baseline = Some(Box::new(AcceptedText {
                        annotation: prior.reference().to_string(),
                        text: text.into(),
                        citations: citations(reader, &prior, as_of)?,
                        author: prior.author,
                    }));
                }
            } else {
                pending.push(prior);
            }
        }
    }
    Ok(baseline)
}

/// An authored annotation's text; a card names its kind and author too.
pub(crate) fn annotation(
    reader: &Reader<'_>,
    revision: &RevisionReference,
    card: bool,
    as_of: Option<AnnotationAt>,
) -> Result<SlotContent, Failure> {
    let Some(found) = reader.annotation_at(revision, as_of)? else {
        // A family with no current revision was withdrawn; one never stored
        // may still arrive.
        let first = RevisionReference::exact(revision.root.clone(), revision.root.clone());
        return Ok(SlotContent::Absent {
            state: if revision.revision.is_none() && reader.annotation_at(&first, as_of)?.is_some()
            {
                TargetState::Withdrawn
            } else {
                TargetState::Waiting
            },
            reason: None,
        });
    };
    let fact = found.fact;
    let text = match fact.text() {
        Some(text) => text.to_owned(),
        None => fact
            .value
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_default(),
    };
    let reference =
        Reference::Annotation(RevisionReference::exact(fact.root.clone(), fact.id.clone()))
            .to_string();
    Ok(if card {
        SlotContent::Card {
            card: Box::new(Card::Fields {
                title: format!("{} by {}", fact.kind.as_str(), fact.author),
                figures: vec![figure("text", text), figure("annotation", reference)],
            }),
        }
    } else {
        let review = review(reader, &fact, as_of)?;
        SlotContent::Text {
            accepted: if matches!(review, None | Some(PageReview::Accepted)) {
                None
            } else {
                accepted_text(reader, &fact, as_of)?
            },
            review,
            citations: citations(reader, &fact, as_of)?,
            annotation: reference,
            annotation_kind: fact.kind.as_str().into(),
            author: fact.author,
            text,
        }
    })
}

/// How one citation stands now: the cited text is read again and compared
/// with the hash stored when it was cited. Nothing about the state is stored.
/// At a past position a cited annotation is the revision that stood then;
/// captured text is read as the index holds it now.
fn citation(
    reader: &Reader<'_>,
    link: &AnnotationLink,
    as_of: Option<AnnotationAt>,
) -> Result<Citation, Failure> {
    let target = &link.reference;
    let mut shown = Citation {
        reference: target.to_string(),
        state: TargetState::Current,
        quote: link.quote.as_ref().map(|quote| quote.exact.clone()),
        now: None,
        cited_under: link.reading_version.clone(),
        read_under: None,
        reason: None,
    };
    if !target.holds_text() {
        shown.state = match target {
            Reference::Page(page) if reader.page_at(page, as_of)?.is_none() => TargetState::Waiting,
            // Held elsewhere: Polylogue cannot check it.
            Reference::Url(_)
            | Reference::File { .. }
            | Reference::Repo(_)
            | Reference::Cwd(_)
            | Reference::Sinex(_) => TargetState::Outside,
            // Held here without text to compare.
            _ => TargetState::Current,
        };
        return Ok(shown);
    }
    if let Reference::Annotation(revision) = target
        && reader.annotation_at(revision, as_of)?.is_none()
    {
        let first = RevisionReference::exact(revision.root.clone(), revision.root.clone());
        shown.state =
            if revision.revision.is_none() && reader.annotation_at(&first, as_of)?.is_some() {
                TargetState::Withdrawn
            } else {
                TargetState::Waiting
            };
        return Ok(shown);
    }
    let mut text = String::new();
    let found = match reader.visit_reference_text(target, |piece| {
        text.push_str(piece);
        Ok(ControlFlow::Continue(()))
    }) {
        Ok(found) => found,
        Err(error) => {
            let failure = Failure::from(error);
            if ends_the_read(&failure) {
                return Err(failure);
            }
            shown.state = TargetState::Missing;
            shown.reason = Some(failure.error.message);
            return Ok(shown);
        }
    };
    if found.is_none() {
        shown.state = TargetState::Waiting;
        return Ok(shown);
    }
    // A citation whose target was not stored when written has no hash yet:
    // it is taken as current until the hash on arrival exists.
    if link
        .seen_hash
        .is_some_and(|seen| seen != BlobHash(*blake3::hash(text.as_bytes()).as_bytes()))
    {
        shown.state = TargetState::Changed;
        // The text now is shown beside the quote for passages, not for a
        // whole session or range.
        if target.message().is_some() {
            shown.now = Some(text);
        }
        let now = reader.reading_version(target)?;
        if now != shown.cited_under {
            shown.read_under = now;
        }
    }
    Ok(shown)
}

/// Captured text quoted exactly: the text the reference names now, who
/// wrote it and when, and whether it still reads as it did when the slot
/// was placed.
fn excerpt(
    reader: &Reader<'_>,
    slot: &Annotation,
    target: &Reference,
) -> Result<SlotContent, Failure> {
    let mut text = String::new();
    let found = reader.visit_reference_text(target, |piece| {
        text.push_str(piece);
        Ok(ControlFlow::Continue(()))
    })?;
    if found.is_none() {
        return Ok(SlotContent::Absent {
            state: TargetState::Waiting,
            reason: None,
        });
    }
    let seen = slot
        .fact
        .links
        .iter()
        .find(|link| link.role == LinkRole::About)
        .and_then(|link| link.seen_hash);
    let state = match seen {
        Some(seen) if seen != BlobHash(*blake3::hash(text.as_bytes()).as_bytes()) => {
            TargetState::Changed
        }
        _ => TargetState::Current,
    };
    let message = match target.message() {
        Some(id) => reader
            .message_with_block_selection(id)?
            .map(|found| found.0),
        None => None,
    };
    Ok(match message {
        Some(message) => SlotContent::Excerpt {
            text,
            author: match WrittenBy::of(&message) {
                WrittenBy::Human => ValueState::known("user".into()),
                WrittenBy::Model => ValueState::known("model".into()),
                WrittenBy::Harness => ValueState::known(format!("[{}]", message.session.origin())),
                WrittenBy::Tool => ValueState::known("[tool]".into()),
                WrittenBy::Unknown => ValueState::Unknown {
                    reason: Some("author not established by source".into()),
                },
            },
            session: Some(Reference::Session(message.session.clone()).to_string()),
            time: TimeValue {
                at: message.at,
                evidence: message.time_accuracy(),
            },
            state,
        },
        None => SlotContent::Excerpt {
            text,
            author: ValueState::NotApplicable,
            session: None,
            time: TimeValue::unknown(),
            state,
        },
    })
}

#[cfg(test)]
mod tests;
