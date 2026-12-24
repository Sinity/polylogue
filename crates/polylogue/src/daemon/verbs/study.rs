//! `read` on a `study:` selection: the study's outline, generated from the
//! records that belong to it and read like a page.
use super::presentation::{Listing, render};
use super::{Selection, StepDone};
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use crate::protocol::ProductCode as _;
use crate::protocol::not_built;
use crate::protocol::steps::ReadStep;
use crate::study::{Entry, Part, Study};
use polylogue_model::annotation::values::SlotMode;
use polylogue_model::read::{
    Figure, HeaderKind, ItemKind, ReadHeader, ReadItem, ReadOptions, SelectionKey, SlotContent,
    SlotItem, Source, ValueState,
};
use polylogue_model::{Code, Reference, RevisionReference};
use polylogue_store::Reader;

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

pub(crate) fn read(
    step: ReadStep,
    asked: &RevisionReference,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    let plain = ReadOptions {
        view: step.options.view,
        ..ReadOptions::default()
    };
    if step.options != plain
        || step.options.view != plain_view()
        || step.delivery.streams()
        || asked.revision.is_some()
    {
        return Err(not_built(
            "views, ranges, past positions and streams of a study's outline",
            "studies.md#reading",
        )
        .into());
    }
    let mut request = super::read::request_for(step, Reference::Study(asked.clone()).to_string())?;
    let context = call.context()?;
    let deadline = context
        .invocation()
        .accepted_request()
        .map_or(Default::default(), |request| request.deadline);
    let reader = call.reader()?;
    let study = Study::load(&reader, asked, &context)?.ok_or_else(|| no_study(asked))?;
    request.target = study.reference();
    let mut lines = Vec::new();
    for part in Part::ALL {
        let mut entries = study
            .entries
            .iter()
            .filter(|entry| entry.part == part)
            .peekable();
        if entries.peek().is_some() {
            lines.push(Line::Heading(part));
            lines.extend(entries.map(Line::Entry));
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
    if let Some(shape) = &study.answer_shape {
        figures.push(figure("an answer is", shape.clone().into()));
    }
    let address = Reference::Study(RevisionReference::exact(
        study.root.clone(),
        study.record.fact.id.clone(),
    ));
    let listing = Listing {
        header: ReadHeader {
            target: study.reference(),
            view: request.options.view,
            title: ValueState::known(study.question.clone()),
            kind: HeaderKind::Record {
                record_type: "study".into(),
            },
            figures,
            zone: Some(context.clock.day.zone_name().to_owned()),
            snapshot: None,
            options: None,
        },
        notes: Vec::new(),
        count: lines.len(),
        selection: SelectionKey::address(&address).map_err(Failure::internal)?,
        address: address.to_string(),
    };
    render(
        &request,
        &reader,
        &context,
        deadline,
        listing,
        |index, _| item(&reader, &study, index, &lines[index]),
    )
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
            let shows = match super::page::annotation_content(reader, &exact, false, None) {
                Err(failure) if failure.is(Code::Internal) => return Err(failure),
                shown => shown?,
            };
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
