//! `read` of a page: its record, then its slots in the linear layout's
//! order, each with what it shows at this read. Everything shown is read
//! from the archive now; a query slot runs its query. Nothing here calls a
//! model.
use super::printed;
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use crate::daemon::verbs::StepDone;
use crate::protocol::line::StepAnswer;
use crate::protocol::not_built;
use crate::protocol::steps::ReadStep;
use polylogue_model::annotation::values::{self, SlotForm, SlotMode};
use polylogue_model::annotation::{Annotation, LinkRole, TargetState};
use polylogue_model::page::{PlacedSlot, reading_order};
use polylogue_model::read::{
    Card, Figure, HeaderKind, ItemKind, ReadDocument, ReadFooter, ReadHeader, ReadItem,
    ReadOptions, ReadPage, ReadPageSnapshot, SlotContent, SlotItem, SlotTable, Source, TimeValue,
    ValueState, View,
};
use polylogue_model::{BlobHash, Code, Reference, RevisionReference, WrittenBy};
use polylogue_reading::operation::Context;
use polylogue_store::Reader;
use std::ops::ControlFlow;
use std::sync::Arc;

fn figure(name: &str, value: impl Into<serde_json::Value>) -> Figure {
    Figure {
        name: name.into(),
        value: ValueState::known(value.into()),
        unit: None,
    }
}

/// The options a page read takes: the document encoding. A page reads whole,
/// in the linear layout.
fn check(step: &ReadStep) -> Result<polylogue_model::read::Format, Failure> {
    let format = crate::daemon::verbs::read::check(step)?;
    match step.options.view {
        View::Transcript => {}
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
        ..ReadOptions::default()
    };
    if step.options != plain || step.cursor.is_some() || step.delivery.streams() {
        return Err(not_built(
            "ranges, past states, show and hide words, cursors and streams of a page read (it reads whole)",
            "pages.md#reading",
        )
        .into());
    }
    Ok(format.unwrap_or(polylogue_model::read::Format::Json))
}

pub(crate) fn read(
    step: ReadStep,
    reference: &RevisionReference,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    let format = check(&step)?;
    let reader = call.reader()?;
    let context = call.context()?;
    let page = reader.page(reference)?.ok_or_else(|| {
        Failure::not_found(format!(
            "no page {0}; make it with `polylogue {0} note 'TITLE' --as page`",
            printed(reference)
        ))
    })?;
    // A record or a slot stored in a shape this build does not read is
    // shown with the reason, as far as it can be read; the rest of the page
    // reads as it is.
    let record = page.record.fact.value.clone().unwrap_or_default();
    let field = |name: &str| record[name].as_str().unwrap_or("unknown").to_owned();
    let mut unreadable = Vec::new();
    let slots = reading_order(
        reader
            .page_slots(&page.root)?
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
    if let Err(error) = page.record.fact.validate() {
        figures.push(figure(
            "unreadable",
            format!("the stored page record cannot be read: {error}"),
        ));
    }
    let mut notes = Vec::new();
    match &page.current {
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
    let mut items = slots
        .iter()
        .map(|slot| item(&reader, &context, slot))
        .collect::<Result<Vec<_>, Failure>>()?;
    // Where an unreadable slot sits is part of what cannot be read: it
    // follows the slots that can.
    items.extend(unreadable.into_iter().map(|(slot, error)| {
        let own = polylogue_model::page::slot_reference(&slot.fact.root).to_string();
        ReadItem {
            source: Source::record(own.clone()),
            kind: ItemKind::Slot {
                slot: Box::new(SlotItem {
                    slot: own,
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
                    author: slot.fact.author,
                    shows: SlotContent::Absent {
                        state: TargetState::Missing,
                        reason: Some(format!("the stored slot cannot be read: {error}")),
                    },
                }),
            },
        }
    }));
    let target = if reference.revision.is_some() {
        printed(&shown)
    } else {
        format!("page:{}", page.name())
    };
    let document = ReadDocument {
        header: ReadHeader {
            target: target.clone(),
            view: step.options.view,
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
        },
        footer: ReadFooter {
            shown: items.len() as u64,
            count: ValueState::known(items.len() as u64),
            ..ReadFooter::default()
        },
        items,
    };
    let page = ReadPage {
        format,
        snapshot: ReadPageSnapshot {
            query: target,
            ran_at: context.ran_at,
            read_position: reader.read_position()?,
            missing: Vec::new(),
            incomplete: Vec::new(),
        },
        document,
    };
    let mut answer = command_surface::Answer::ok(StepAnswer::Read(Box::new(page)));
    answer.envelope.notes = notes;
    Ok(answer.into())
}

fn item(
    reader: &Reader<'_>,
    context: &Arc<Context>,
    slot: &PlacedSlot,
) -> Result<ReadItem, Failure> {
    let fact = &slot.annotation.fact;
    let value = &slot.slot;
    // The slot by its family: withdrawing that takes the slot off the page
    // whatever revisions moved it.
    let own = slot.reference().to_string();
    Ok(ReadItem {
        source: Source::record(
            slot.about()
                .map_or_else(|| own.clone(), ToString::to_string),
        ),
        kind: ItemKind::Slot {
            slot: Box::new(SlotItem {
                slot: own,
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
                shows: match shows(reader, context, slot) {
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
    .any(|code| code.as_str() == failure.code())
}

/// What the slot shows now.
fn shows(
    reader: &Reader<'_>,
    context: &Arc<Context>,
    slot: &PlacedSlot,
) -> Result<SlotContent, Failure> {
    if let Some(heading) = &slot.slot.heading {
        return Ok(SlotContent::Heading {
            text: heading.text.clone(),
            level: heading.level,
        });
    }
    if let Some(query) = &slot.slot.query {
        return Ok(SlotContent::Query {
            query: query.clone(),
            table: rows(reader, context, query)?,
        });
    }
    let Some(target) = slot.about() else {
        return Ok(SlotContent::Absent {
            state: TargetState::Missing,
            reason: None,
        });
    };
    let card = slot.slot.form == Some(SlotForm::Card);
    match target {
        Reference::Annotation(revision) => annotation(reader, revision, card),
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
        Reference::Page(page) => Ok(match reader.page(page)? {
            Some(found) => {
                let title = match found.record.fact.validate() {
                    Ok(values::Value::Page(record)) => record.title,
                    _ => found.name().to_owned(),
                };
                let mut figures = vec![
                    figure("page", format!("page:{}", found.name())),
                    figure("slots", reader.page_slots(&found.root)?.len()),
                ];
                if found.current.is_none() {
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

/// An authored annotation's text; a card names its kind and author too.
fn annotation(
    reader: &Reader<'_>,
    revision: &RevisionReference,
    card: bool,
) -> Result<SlotContent, Failure> {
    let Some(found) = reader.annotation(revision)? else {
        // A family with no current revision was withdrawn; one never stored
        // may still arrive.
        let first = RevisionReference::exact(revision.root.clone(), revision.root.clone());
        return Ok(SlotContent::Absent {
            state: if revision.revision.is_none() && reader.annotation(&first)?.is_some() {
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
        SlotContent::Text {
            annotation: reference,
            annotation_kind: fact.kind.as_str().into(),
            author: fact.author,
            text,
        }
    })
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

/// The first page of a query slot's rows, asked at this read. A query that
/// is refused shows its refusal in the slot; the rest of the page still
/// reads. Only the read's own deadline or cancellation ends the page.
fn rows(
    reader: &Reader<'_>,
    context: &Arc<Context>,
    query: &str,
) -> Result<ValueState<SlotTable>, Failure> {
    let ask = crate::daemon::query::QueryRequest::new(query, Arc::clone(context));
    let answer = match crate::daemon::query::page(reader, ask) {
        Ok(answer) => answer,
        Err(failure) if ends_the_read(&failure) => return Err(failure),
        Err(failure) => {
            return Ok(ValueState::Error {
                reason: failure.error.message,
            });
        }
    };
    Ok(match answer.value {
        crate::protocol::query::Answer::Rows(rows) => {
            let columns: Vec<String> = rows.columns.iter().map(|c| c.name.clone()).collect();
            ValueState::known(SlotTable {
                unit: rows.unit,
                rows: rows
                    .rows
                    .iter()
                    .map(|row| {
                        columns
                            .iter()
                            .map(|column| row.get(column).cloned().unwrap_or_default())
                            .collect()
                    })
                    .collect(),
                columns,
                more: rows.next.is_some(),
            })
        }
        _ => ValueState::Unavailable {
            reason: "the query measures; a measure on a page is not built".into(),
        },
    })
}
