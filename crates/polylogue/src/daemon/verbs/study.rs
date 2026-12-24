//! `read` on a `study:` selection: the study's outline, generated from the
//! records that belong to it and read like a page.
use super::presentation::{Listing, render, restarting};
use super::{Selection, StepDone};
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use crate::protocol::ProductCode as _;
use crate::protocol::not_built;
use crate::protocol::steps::ReadStep;
use crate::study::{Entry, Part, Study};
use command_surface::Answer;
use polylogue_model::annotation::values::SlotMode;
use polylogue_model::read::{
    Figure, HeaderKind, ItemKind, ReadDelivery, ReadFooter, ReadHeader, ReadItem, ReadOptions,
    SelectionKey, SlotContent, SlotItem, Source, ValueState,
};
use polylogue_model::{BlobHash, Code, Reference, RevisionReference};
use polylogue_reading::operation::Context;
use polylogue_store::Reader;
use std::sync::Arc;

/// The study a line selects, when its selection is one `study:` reference.
pub(crate) fn selected(selection: &Selection) -> Option<&RevisionReference> {
    match selection.references() {
        Ok([Reference::Study(study)]) => Some(study),
        _ => None,
    }
}

pub(crate) fn no_study(asked: &RevisionReference) -> Failure {
    let study = Reference::Study(asked.clone());
    Failure::not_found(format!(
        "no {study}; start it with `polylogue {study} note 'QUESTION' --as study`"
    ))
}

enum Line<'a> {
    Heading(Part),
    Entry(&'a Entry),
}

/// A study's outline in the order it is read.
struct Outline {
    study: Study,
    lines: Vec<(Option<Part>, usize)>,
    header: ReadHeader,
    address: Reference,
}

impl Outline {
    fn load(
        reader: &Reader<'_>,
        asked: &RevisionReference,
        options: &ReadOptions,
        context: &Arc<Context>,
    ) -> Result<Self, Failure> {
        let study = Study::load(reader, asked, context)?.ok_or_else(|| no_study(asked))?;
        let mut lines = Vec::new();
        for part in Part::ALL {
            let mut entries = study
                .entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| entry.part == part)
                .peekable();
            if entries.peek().is_some() {
                lines.push((Some(part), 0));
                lines.extend(entries.map(|(at, _)| (None, at)));
            }
        }
        let figure = |name: &str, value: serde_json::Value| Figure {
            name: name.into(),
            value: ValueState::known(value),
            unit: None,
        };
        let mut figures = vec![
            figure("name", study.name.clone().into()),
            figure("records", study.entries.len().into()),
            figure("open questions", study.count(|entry| entry.open).into()),
            figure(
                "no longer standing",
                study.count(|entry| entry.standing != "stands").into(),
            ),
        ];
        if let Some(design) = study.design() {
            figures.push(figure("design", design.into()));
        }
        if let Some(shape) = &study.answer_shape {
            figures.push(figure("an answer is", shape.clone().into()));
        }
        let header = ReadHeader {
            target: study.reference(),
            view: options.view,
            title: ValueState::known(study.question.clone()),
            kind: HeaderKind::Record {
                record_type: "study".into(),
            },
            figures,
            zone: Some(context.clock.day.zone_name().to_owned()),
            snapshot: None,
            options: None,
        };
        let address = Reference::Study(RevisionReference::exact(
            study.root.clone(),
            study.record.fact.id.clone(),
        ));
        Ok(Self {
            study,
            lines,
            header,
            address,
        })
    }

    fn item(&self, reader: &Reader<'_>, index: usize) -> Result<ReadItem, Failure> {
        let line = match self.lines[index] {
            (Some(part), _) => Line::Heading(part),
            (None, at) => Line::Entry(&self.study.entries[at]),
        };
        item(reader, &self.study, index, &line)
    }

    /// The same while the same records stand the same way.
    fn version(&self) -> Result<BlobHash, Failure> {
        let entries: Vec<_> = self
            .study
            .entries
            .iter()
            .map(|entry| {
                (
                    entry.annotation.fact.reference().to_string(),
                    self.study.relation(entry),
                )
            })
            .collect();
        let shown = (self.address.to_string(), entries);
        Ok(BlobHash::of(
            &serde_json::to_vec(&shown).map_err(Failure::internal)?,
        ))
    }
}

fn check(step: &ReadStep, asked: &RevisionReference) -> Result<(), Failure> {
    let plain = ReadOptions {
        view: step.options.view,
        ..ReadOptions::default()
    };
    if step.options != plain
        || step.options.view != plain_view()
        || step.delivery == ReadDelivery::Bundle
        || asked.revision.is_some()
    {
        return Err(not_built(
            "views, ranges, past positions and bundles of a study's outline",
            "studies.md#reading",
        )
        .into());
    }
    Ok(())
}

pub(crate) fn read(
    step: ReadStep,
    asked: &RevisionReference,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    check(&step, asked)?;
    let mut request = super::read::request_for(step, Reference::Study(asked.clone()).to_string())?;
    let context = call.context()?;
    let deadline = context
        .invocation()
        .accepted_request()
        .map_or(Default::default(), |request| request.deadline);
    let reader = call.reader()?;
    let outline = Outline::load(&reader, asked, &request.options, &context)?;
    request.target = outline.study.reference();
    let listing = Listing {
        header: outline.header.clone(),
        notes: Vec::new(),
        count: outline.lines.len(),
        selection: SelectionKey::address(&outline.address).map_err(Failure::internal)?,
        address: outline.address.to_string(),
        version: Some(outline.version()?),
    };
    let page = render(
        &request,
        &reader,
        &context,
        deadline,
        listing,
        |index, _| outline.item(&reader, index),
    );
    restarting(page, &request, &context, deadline)
}

/// The whole outline as a stream, as a file takes it.
pub(crate) fn stream(
    step: ReadStep,
    asked: &RevisionReference,
    call: &Call<'_>,
    context: &Arc<Context>,
    output: &mut dyn std::io::Write,
) -> Result<Answer<ReadFooter>, Failure> {
    check(&step, asked)?;
    let mut request = super::read::request_for(step, Reference::Study(asked.clone()).to_string())?;
    let reader = call.reader()?;
    let outline = Outline::load(&reader, asked, &request.options, context)?;
    request.target = outline.study.reference();
    let items = (0..outline.lines.len())
        .map(|index| {
            reader.check()?;
            outline.item(&reader, index)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let missing = call.daemon.missing(&reader)?;
    let footer = polylogue_reading::stream_items(
        &reader,
        call.daemon,
        &request,
        context,
        outline.address.clone(),
        outline.header.clone(),
        items,
        output,
    )?;
    Ok(crate::protocol::read(footer, &missing))
}

fn plain_view() -> polylogue_model::read::View {
    ReadOptions::default().view
}

fn item(
    reader: &Reader<'_>,
    study: &Study,
    index: usize,
    line: &Line<'_>,
) -> Result<ReadItem, Failure> {
    let (source, author, caption, shows) = match line {
        Line::Heading(part) => (
            study.reference(),
            study.record.fact.author.clone(),
            None,
            SlotContent::Heading {
                text: part.heading().into(),
                level: 2,
            },
        ),
        Line::Entry(entry) => {
            let fact = &entry.annotation.fact;
            let exact = RevisionReference::exact(fact.root.clone(), fact.id.clone());
            let mut shows = match super::page::annotation_content(reader, &exact, false, None) {
                Err(failure) if failure.is(Code::Internal) => return Err(failure),
                shown => shown?,
            };
            // A study's records are not proposals for a page; how they stand
            // is said with their relation.
            if let SlotContent::Text { review, .. } = &mut shows {
                *review = None;
            }
            (
                fact.reference().to_string(),
                fact.author.clone(),
                study.relation(entry),
                shows,
            )
        }
    };
    Ok(ReadItem {
        source: Source::record(source.clone()),
        kind: ItemKind::Slot {
            slot: Box::new(SlotItem {
                slot: source,
                revision: None,
                parent: None,
                position: index.to_string(),
                mode: SlotMode::Current,
                form: None,
                caption,
                x: None,
                y: None,
                w: None,
                h: None,
                author,
                shows,
            }),
        },
    })
}
