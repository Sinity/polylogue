//! The brief of a study: enough for another agent to continue it.
use super::fit::{Fitter, Item, Quote};
use super::notes::day;
use super::{BriefContext, PreparedBrief, first_line};
use crate::study::{Entry, Part, Study};
use polylogue_model::{DeliveryEvent, Reference, RevisionReference};
use polylogue_store::StoreError;

pub(super) fn study(
    brief: &BriefContext<'_, '_>,
    asked: &RevisionReference,
    budget: u64,
) -> Result<PreparedBrief, StoreError> {
    let study = Study::load(brief.reader, asked, brief.context)?
        .ok_or_else(|| StoreError::NotFound(Reference::Study(asked.clone()).to_string()))?;
    let name = study.reference();
    let mut fit = Fitter::new(budget, first_line("study brief", brief.delivery_id));
    let mut question = Item::new(
        format!("{name}, asked by {}", study.record.fact.author),
        vec![name.clone(), study.record.fact.reference().to_string()],
    )
    .quoting(Quote {
        text: study.question.clone(),
        pull: format!("polylogue {name} read"),
        ..Quote::default()
    });
    if let Some(shape) = &study.answer_shape {
        question.quotes.push(Quote {
            label: Some("what counts as an answer".into()),
            text: shape.clone(),
            pull: format!("polylogue {name} read"),
            ..Quote::default()
        });
    }
    fit.section(
        "The question:",
        [question],
        "question",
        "polylogue REF read",
    );
    let pull = format!("polylogue {name} read");
    for part in Part::ALL {
        fit.section(
            &format!("{}:", part.heading()),
            study
                .entries
                .iter()
                .filter(|entry| entry.part == part)
                .map(|entry| item(brief, &study, entry))
                .collect::<Vec<_>>(),
            part.heading(),
            &pull,
        );
    }
    let closing = format!(
        "{} records, {} open questions, {} no longer standing. Continue it by writing into it; \
         a note about one of its records belongs to it too:\n\
         `polylogue {name} note 'TEXT' --as question` (or claim, finding, decision)\n\
         `polylogue annotation:ID note 'TEXT' --as finding --challenges annotation:ID@REVISION --evidence REF` (or --supports, --corrects, --derived-from)\n\
         `polylogue {name} note 'TEXT' --as finding --replies-to {name}` states an answer; `--replies-to annotation:ID@REVISION` answers a question",
        study.entries.len(),
        study.count(|entry| entry.open),
        study.count(|entry| entry.standing != "stands"),
    );
    fit.finish(DeliveryEvent::SessionBrief, &closing)
}

fn item(brief: &BriefContext<'_, '_>, study: &Study, entry: &Entry) -> Item<'static> {
    let fact = &entry.annotation.fact;
    let reference = fact.reference().to_string();
    let mut item = Item::new(
        format!(
            "{}[{}] by {}  {}  {reference}",
            "  ".repeat(entry.depth.min(4)),
            fact.kind.as_str(),
            fact.author,
            day(fact.created_at, brief.context.clock.day.zone()),
        ),
        vec![reference.clone()],
    )
    .quoting(Quote {
        text: fact.text().unwrap_or_default().into(),
        pull: format!("polylogue {reference} read"),
        ..Quote::default()
    });
    item.facts.extend(study.relation(entry));
    item
}
