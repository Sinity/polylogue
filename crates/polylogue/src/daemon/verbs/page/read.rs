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
use polylogue_model::annotation::{
    Annotation, AnnotationFact, AnnotationLink, LinkRole, TargetState,
};
use polylogue_model::page::{PlacedSlot, SlotBody, reading_order};
use polylogue_model::quotation::is_cited;
use polylogue_model::read::{
    AcceptedText, AnnotationAt, CapturedPlace, Card, Citation, Figure, HeaderKind, ItemKind,
    PageReview, ReadHeader, ReadItem, ReadOptions, SelectionKey, SlotContent, SlotItem, Source,
    StatementFacts, StatementRelation, TimeValue, ValueState, View,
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
    // Earlier steps may have changed the page: only this read starts again.
    let page = render(&mut request, reference, call, &context, deadline);
    super::super::presentation::restarting(page, &request, &context, deadline)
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
        version: Some(version(&reader, &shown, &slots, &unreadable, as_of)?),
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

/// What a page's cursor rests on: its record, its slots in order and the
/// revision each of them shows. A long page can so be read to its end while
/// sessions are being captured; a change to the page itself makes the
/// cursor stale.
fn version(
    reader: &Reader<'_>,
    page: &RevisionReference,
    slots: &[PlacedSlot],
    unreadable: &[(Annotation, String)],
    as_of: Option<AnnotationAt>,
) -> Result<BlobHash, Failure> {
    let mut held = vec![(printed(page), None)];
    for slot in slots {
        let shown = match slot.body().ok().and_then(|body| body.target()) {
            Some(Reference::Annotation(revision)) => reader
                .annotation_at(revision, as_of)?
                .map(|found| found.fact.id),
            _ => None,
        };
        held.push((slot.annotation.fact.id.clone(), shown));
    }
    held.extend(
        unreadable
            .iter()
            .map(|(slot, _)| (slot.fact.id.clone(), None)),
    );
    Ok(BlobHash::of(
        &serde_json::to_vec(&held).map_err(Failure::internal)?,
    ))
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
        Ok(body) => shows(reader, context, limit, slot, body, as_of, contents),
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

fn fields(title: String, figures: Vec<Figure>) -> SlotContent {
    SlotContent::Card {
        card: Box::new(Card::Fields { title, figures }),
    }
}

/// Contents counts citations without building the text of accepted ancestors.
fn summary(
    reader: &Reader<'_>,
    fact: &AnnotationFact,
    as_of: Option<AnnotationAt>,
) -> Result<SlotContent, Failure> {
    let mut figures = Vec::new();
    let review = review(reader, fact, as_of)?;
    if let Some(state) = review {
        figures.push(figure("review", state.label()));
    }
    figures.push(figure(
        "read",
        format!("polylogue {} read", fact.reference()),
    ));
    let mut total = 0usize;
    let mut changed = 0usize;
    for link in cited_links(fact) {
        total += 1;
        if citation_state(reader, link, as_of)?.0 == TargetState::Changed {
            changed += 1;
        }
    }
    figures.push(figure("citations", total));
    figures.push(figure("changed", changed));
    let text = annotation_text(fact);
    let first = if review == Some(PageReview::Rejected) {
        "rejected"
    } else {
        text.lines().next().unwrap_or_default()
    };
    Ok(fields(
        format!("{} by {} · {first}", fact.kind.as_str(), fact.author),
        figures,
    ))
}

/// Resolve the target once for either view. Contents never runs a question
/// or loads a saved table.
fn shows(
    reader: &Reader<'_>,
    context: &Arc<Context>,
    limit: &ReadLimit,
    slot: &PlacedSlot,
    body: SlotBody<'_>,
    as_of: Option<AnnotationAt>,
    contents: bool,
) -> Result<SlotContent, Failure> {
    let card = slot.slot.form == Some(SlotForm::Card);
    let target = match body {
        SlotBody::Heading(heading) => {
            return Ok(SlotContent::Heading {
                text: heading.text.clone(),
                level: heading.level,
            });
        }
        SlotBody::Empty => {
            return Ok(SlotContent::Absent {
                state: TargetState::Missing,
                reason: contents.then(|| "empty slot".into()),
            });
        }
        SlotBody::Referent(Reference::Annotation(revision)) => {
            let Some(found) = reader.annotation_at(revision, as_of)? else {
                return Ok(SlotContent::Absent {
                    state: absent_state(reader, revision, as_of)?,
                    reason: None,
                });
            };
            let fact = &found.fact;
            return if contents {
                summary(reader, fact, as_of)
            } else if card {
                Ok(fields(
                    format!("{} by {}", fact.kind.as_str(), fact.author),
                    vec![
                        figure("text", annotation_text(fact)),
                        figure("annotation", fact.reference().to_string()),
                    ],
                ))
            } else {
                annotation_content(reader, fact, as_of)
            };
        }
        SlotBody::Live(query) if contents => {
            return Ok(fields(
                format!("query {}", query.lines().next().unwrap_or_default()),
                Vec::new(),
            ));
        }
        SlotBody::Kept(target) | SlotBody::Referent(target) if contents => {
            return Ok(fields(
                slot.slot
                    .caption
                    .clone()
                    .unwrap_or_else(|| target.to_string()),
                vec![figure("read", format!("polylogue {target} read"))],
            ));
        }
        SlotBody::Live(query) => return preview::live(reader, context, limit, query),
        SlotBody::Kept(result) => return preview::saved(reader, context, limit, result),
        SlotBody::Referent(target) => target,
    };
    match target {
        Reference::Message(_) | Reference::Block { .. } | Reference::Span { .. } if !card => {
            excerpt(reader, &slot.annotation, target, as_of)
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
                fields(title, figures)
            }
            None => SlotContent::Absent {
                state: TargetState::Waiting,
                reason: None,
            },
        }),
        other => Ok(fields(other.to_string(), Vec::new())),
    }
}

fn review(
    reader: &Reader<'_>,
    fact: &AnnotationFact,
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

fn cited_links(fact: &AnnotationFact) -> impl Iterator<Item = &AnnotationLink> {
    fact.links
        .iter()
        .filter(|link| link.role == LinkRole::Cites)
}

/// The places a text cites, in the order its footnotes cite them.
fn citations(
    reader: &Reader<'_>,
    fact: &AnnotationFact,
    as_of: Option<AnnotationAt>,
) -> Result<Vec<Citation>, Failure> {
    let written = fact
        .text()
        .map(polylogue_model::markdown::cited_places)
        .unwrap_or_default();
    let mut links: Vec<_> = cited_links(fact).collect();
    links.sort_by_cached_key(|link| {
        let exact = link.quote.as_ref().map(|quote| quote.exact.as_str());
        written
            .iter()
            .position(|(place, quotation)| {
                is_cited(&link.reference, exact, place, quotation.as_deref())
            })
            .unwrap_or(written.len())
    });
    links
        .into_iter()
        .map(|link| citation(reader, link, as_of))
        .collect()
}

fn bases(fact: &AnnotationFact) -> Vec<RevisionReference> {
    fact.links
        .iter()
        .filter_map(|link| match &link.reference {
            Reference::Annotation(base)
                if link.role == LinkRole::Revises
                    && base.root == fact.root
                    && base.revision.is_some() =>
            {
                Some(base.clone())
            }
            _ => None,
        })
        .collect()
}

/// A merge with distinct accepted ancestors has no single baseline. Keep
/// only the addresses on the frontier and read citations once it is unique.
fn accepted_ancestor(
    reader: &Reader<'_>,
    fact: &AnnotationFact,
    as_of: Option<AnnotationAt>,
) -> Result<Option<AcceptedText>, Failure> {
    let mut seen = std::collections::BTreeSet::new();
    let mut pending = vec![bases(fact)];
    let mut baseline = None;
    while let Some(parents) = pending.pop() {
        for base in parents {
            if !seen.insert(base.clone()) {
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
                if prior.text().is_some() {
                    baseline = Some(prior);
                }
            } else {
                pending.push(bases(&prior));
            }
        }
    }
    baseline
        .map(|prior| accepted_text(reader, &prior, as_of))
        .transpose()
}

fn accepted_text(
    reader: &Reader<'_>,
    fact: &AnnotationFact,
    as_of: Option<AnnotationAt>,
) -> Result<AcceptedText, Failure> {
    Ok(AcceptedText {
        annotation: fact.reference().to_string(),
        text: annotation_text(fact).into_owned(),
        citations: citations(reader, fact, as_of)?,
        author: fact.author.clone(),
    })
}

/// A brief includes only the approved text. Do not fetch the citations
/// of a proposal whose text the brief will omit.
pub(crate) fn brief_text(
    reader: &Reader<'_>,
    fact: &AnnotationFact,
) -> Result<(Option<PageReview>, Option<AcceptedText>), Failure> {
    let state = review(reader, fact, None)?;
    let approved = match state {
        None | Some(PageReview::Accepted) => Some(accepted_text(reader, fact, None)?),
        _ => accepted_ancestor(reader, fact, None)?,
    };
    Ok((state, approved))
}

/// A family without a head was withdrawn only if its first revision existed.
fn absent_state(
    reader: &Reader<'_>,
    revision: &RevisionReference,
    as_of: Option<AnnotationAt>,
) -> Result<TargetState, Failure> {
    if revision.revision.is_none() {
        let first = RevisionReference::exact(revision.root.clone(), revision.root.clone());
        if reader.annotation_at(&first, as_of)?.is_some() {
            return Ok(TargetState::Withdrawn);
        }
    }
    Ok(TargetState::Waiting)
}

fn annotation_text(fact: &AnnotationFact) -> std::borrow::Cow<'_, str> {
    match fact.text() {
        Some(text) => text.into(),
        None => fact
            .value
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_default()
            .into(),
    }
}

/// Render the revision already selected by the page, study or brief.
pub(crate) fn annotation_content(
    reader: &Reader<'_>,
    fact: &AnnotationFact,
    as_of: Option<AnnotationAt>,
) -> Result<SlotContent, Failure> {
    let review = review(reader, fact, as_of)?;
    Ok(SlotContent::Text {
        accepted: if matches!(review, None | Some(PageReview::Accepted)) {
            None
        } else {
            accepted_ancestor(reader, fact, as_of)?.map(Box::new)
        },
        review,
        citations: citations(reader, fact, as_of)?,
        annotation: fact.reference().to_string(),
        annotation_kind: fact.kind.as_str().into(),
        author: fact.author.clone(),
        text: annotation_text(fact).into_owned(),
        facts: facts(reader, fact, as_of)?.map(Box::new),
    })
}

/// What the record says beside its text. A reply without any of it says
/// nothing, rather than listing empty fields.
fn facts(
    reader: &Reader<'_>,
    fact: &AnnotationFact,
    as_of: Option<AnnotationAt>,
) -> Result<Option<StatementFacts>, Failure> {
    let mut facts = StatementFacts {
        written_at: fact.created_at,
        ..StatementFacts::default()
    };
    if let Ok(values::Value::Decision(decision)) = fact.validate()
        && let values::DecisionValue::Detail(decision) = *decision
    {
        facts.alternatives = decision.alternatives.unwrap_or_default();
        facts.constraints = decision.constraints.unwrap_or_default();
        facts.reverse_if = decision.reverse_if;
    }
    for link in &fact.links {
        if link.role == LinkRole::Evidence {
            facts.evidence.push(citation(reader, link, as_of)?);
        } else if link.role.is_relation() {
            facts.relations.push(StatementRelation {
                role: link.role,
                reference: link.reference.to_string(),
            });
        }
    }
    Ok((facts != StatementFacts::default()).then_some(facts))
}

/// Annotation spans name exact revisions. An exact revision can still be
/// newer than the page position, even though its bytes are available now.
fn span_visible(
    reader: &Reader<'_>,
    target: &Reference,
    as_of: Option<AnnotationAt>,
) -> Result<bool, Failure> {
    if let Some(at) = as_of
        && let Reference::Span { container, .. } = target
        && let Reference::Annotation(revision) = &**container
    {
        return Ok(reader.annotation_at(revision, Some(at))?.is_some());
    }
    Ok(true)
}

fn citation_state(
    reader: &Reader<'_>,
    link: &AnnotationLink,
    as_of: Option<AnnotationAt>,
) -> Result<(TargetState, Option<String>), Failure> {
    let target = &link.reference;
    if !target.holds_text() {
        return Ok((
            match target {
                Reference::Page(page) if reader.page_at(page, as_of)?.is_none() => {
                    TargetState::Waiting
                }
                Reference::Url(_)
                | Reference::File { .. }
                | Reference::Repo(_)
                | Reference::Cwd(_)
                | Reference::Sinex(_) => TargetState::Outside,
                _ => TargetState::Current,
            },
            None,
        ));
    }
    let exact;
    let source = if let Reference::Annotation(revision) = target {
        let Some(found) = reader.annotation_at(revision, as_of)? else {
            return Ok((absent_state(reader, revision, as_of)?, None));
        };
        exact = found.fact.reference();
        &exact
    } else {
        if !span_visible(reader, target, as_of)? {
            return Ok((TargetState::Waiting, None));
        }
        target
    };
    // Hash in chunks. A whole session or range is never shown beside a quote.
    let hash = match reader.reference_hash(source) {
        Ok(hash) => hash,
        // It was named while part of its text was unrecorded, and still is.
        Err(polylogue_store::StoreError::ReferenceUnavailable { .. })
            if link.seen_hash.is_none() && source.names_whole() =>
        {
            return Ok((TargetState::Current, None));
        }
        Err(error) => {
            let failure = Failure::from(error);
            if ends_the_read(&failure) {
                return Err(failure);
            }
            return Ok((TargetState::Missing, Some(failure.error.message)));
        }
    };
    let state = match hash {
        None => TargetState::Waiting,
        Some(hash) if link.seen_hash.is_some_and(|seen| seen != hash) => TargetState::Changed,
        Some(_) => TargetState::Current,
    };
    Ok((state, None))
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
    let (state, reason) = citation_state(reader, link, as_of)?;
    let mut shown = Citation {
        reference: target.to_string(),
        state,
        quote: link.quote.as_ref().map(|quote| quote.exact.clone()),
        now: None,
        cited_under: link.reading_version.clone(),
        read_under: None,
        reason,
        place: place(reader, target)?.map(Box::new),
    };
    if shown.state == TargetState::Changed {
        if target.message().is_some() {
            shown.now = super::reference_text(reader, target)?;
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
    as_of: Option<AnnotationAt>,
) -> Result<SlotContent, Failure> {
    let text = if span_visible(reader, target, as_of)? {
        super::reference_text(reader, target)?
    } else {
        None
    };
    let Some(text) = text else {
        return Ok(SlotContent::Absent {
            state: TargetState::Waiting,
            reason: None,
        });
    };
    let seen = slot
        .fact
        .links
        .iter()
        .find(|link| link.role == LinkRole::About)
        .and_then(|link| link.seen_hash);
    let state = match seen {
        Some(seen) if seen != BlobHash::of(text.as_bytes()) => TargetState::Changed,
        _ => TargetState::Current,
    };
    let (author, session, time) = match place(reader, target)? {
        Some(place) => (place.author, Some(place.session), place.time),
        None => (ValueState::NotApplicable, None, TimeValue::unknown()),
    };
    Ok(SlotContent::Excerpt {
        text,
        author,
        session,
        time,
        state,
    })
}

/// Who wrote the message a reference is in, or the message it names, and
/// when. `None` for a place outside any stored message.
fn place(reader: &Reader<'_>, target: &Reference) -> Result<Option<CapturedPlace>, Failure> {
    let Some(id) = target.message() else {
        return Ok(None);
    };
    let Some((message, ..)) = reader.message_with_block_selection(id)? else {
        return Ok(None);
    };
    Ok(Some(CapturedPlace {
        author: match WrittenBy::of(&message) {
            WrittenBy::Human => ValueState::known("user".into()),
            WrittenBy::Model => ValueState::known("model".into()),
            WrittenBy::Harness => ValueState::known(format!("[{}]", message.session.origin())),
            WrittenBy::Tool => ValueState::known("[tool]".into()),
            WrittenBy::Unknown => ValueState::Unknown {
                reason: Some("author not established by source".into()),
            },
        },
        session: Reference::Session(message.session.clone()).to_string(),
        time: TimeValue {
            at: message.at,
            evidence: message.time_accuracy(),
        },
    }))
}

#[cfg(test)]
mod tests;
